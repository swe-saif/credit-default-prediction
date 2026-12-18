<?php

declare(strict_types=1);

namespace App;

use App\Http\Request;
use App\Http\Response;
use App\Http\Router;
use App\Ml\MlClient;
use App\Service\AuthService;
use App\Service\CatalogService;
use App\Service\Features;
use App\Service\PredictionService;
use Throwable;

/**
 * The REST API. Every route lives under /api; the Angular app calls it, and it calls the Python model service.
 *
 *   GET  /api/health                 PHP status + model service status
 *   POST /api/auth/register          {name, email, password} -> {user, token}
 *   POST /api/auth/login             {email, password}       -> {user, token}
 *   GET  /api/auth/me                current user (Bearer token)
 *   POST /api/auth/logout            revoke the token
 *   GET  /api/features               names of the 15 model inputs
 *   GET  /api/applicants             applicant catalog, ?page=&per_page=
 *   GET  /api/applicants/{id}        one applicant with all 15 inputs
 *   POST /api/predict                score inputs without saving (no login needed)
 *   POST /api/predictions            score {applicant_id} or {features} and save it (login needed)
 *   GET  /api/predictions            the user's saved predictions
 *   GET  /api/predictions/{id}       one saved prediction
 */
final class App
{
    private readonly Router $router;
    private readonly AuthService $auth;
    private readonly CatalogService $catalog;
    private readonly PredictionService $predictions;

    public function __construct(private readonly Config $config, Database $db, private readonly MlClient $ml)
    {
        $this->auth = new AuthService($db, $config->tokenTtlSeconds);
        $this->catalog = new CatalogService($db);
        $this->predictions = new PredictionService($db, $ml);
        $this->catalog->importIfEmpty($config->catalogCsv);
        $this->router = new Router();
        $this->routes();
    }

    public function handle(Request $request): Response
    {
        if ($request->method === 'OPTIONS') {
            return $this->cors($request, Response::noContent());
        }
        try {
            $response = $this->router->dispatch($request);
        } catch (Throwable $error) {
            error_log('Unhandled error: ' . $error->getMessage());
            $response = Response::error(500, 'Internal server error');
        }

        return $this->cors($request, $response);
    }

    /** Allow the browser to call the API from the configured frontend origins only. */
    private function cors(Request $request, Response $response): Response
    {
        $origin = $request->header('origin');
        $allowed = $this->config->corsOrigins;
        if ($origin !== null && (in_array('*', $allowed, true) || in_array($origin, $allowed, true))) {
            $response
                ->withHeader('Access-Control-Allow-Origin', $origin)
                ->withHeader('Vary', 'Origin')
                ->withHeader('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
                ->withHeader('Access-Control-Allow-Headers', 'Content-Type, Authorization')
                ->withHeader('Access-Control-Max-Age', '600');
        }

        return $response;
    }

    private function routes(): void
    {
        $r = $this->router;

        $r->add('GET', '/api/health', function (): Response {
            $ml = $this->ml->health();

            return Response::json([
                'status' => 'ok',
                'service' => 'php-backend',
                'php_version' => PHP_VERSION,
                'ml_service' => $ml === null ? 'unreachable' : 'ok',
                'model_version' => $ml['model_version'] ?? null,
            ]);
        });

        $r->add('POST', '/api/auth/register', function (Request $request): Response {
            $body = $request->json() ?? [];
            $name = trim((string) ($body['name'] ?? ''));
            $email = trim((string) ($body['email'] ?? ''));
            $password = (string) ($body['password'] ?? '');
            $problems = [];
            if ($name === '' || mb_strlen($name) > 100) {
                $problems[] = 'name is required (at most 100 characters)';
            }
            if (filter_var($email, FILTER_VALIDATE_EMAIL) === false) {
                $problems[] = 'email must be a valid email address';
            }
            if (strlen($password) < 8) {
                $problems[] = 'password must be at least 8 characters';
            }
            if ($problems !== []) {
                return Response::error(422, 'Invalid registration', $problems);
            }
            if ($this->auth->emailExists($email)) {
                return Response::error(409, 'Email is already registered');
            }
            $user = $this->auth->register($name, $email, $password);

            return Response::json(['user' => $user, 'token' => $this->auth->issueToken($user['id'])], 201);
        });

        $r->add('POST', '/api/auth/login', function (Request $request): Response {
            $body = $request->json() ?? [];
            $user = $this->auth->verify((string) ($body['email'] ?? ''), (string) ($body['password'] ?? ''));
            if ($user === null) {
                return Response::error(401, 'Wrong email or password');
            }

            return Response::json(['user' => $user, 'token' => $this->auth->issueToken($user['id'])]);
        });

        $r->add('GET', '/api/auth/me', fn (Request $request): Response => $this->withUser(
            $request,
            fn (array $user): Response => Response::json(['user' => $user])
        ));

        $r->add('POST', '/api/auth/logout', function (Request $request): Response {
            $token = $request->bearerToken();
            if ($token !== null) {
                $this->auth->revoke($token);
            }

            return Response::noContent();
        });

        $r->add('GET', '/api/features', fn (): Response => Response::json(['features' => Features::NAMES]));

        $r->add('GET', '/api/applicants', function (Request $request): Response {
            $page = (int) ($request->query['page'] ?? 1);
            $perPage = (int) ($request->query['per_page'] ?? 20);

            return Response::json($this->catalog->list($page, $perPage));
        });

        $r->add('GET', '/api/applicants/{id}', function (Request $request, array $params): Response {
            $applicant = ctype_digit((string) $params['id']) ? $this->catalog->find((int) $params['id']) : null;

            return $applicant === null ? Response::error(404, 'Applicant not found') : Response::json($applicant);
        });

        $r->add('POST', '/api/predict', function (Request $request): Response {
            $features = $request->json();
            if ($features === null) {
                return Response::error(400, 'Expected a JSON object');
            }
            $scored = $this->predictions->score($features);

            return $scored['ok']
                ? Response::json($scored['result'])
                : Response::error($scored['status'], $scored['error'], $scored['detail']);
        });

        $r->add('POST', '/api/predictions', fn (Request $request): Response => $this->withUser(
            $request,
            function (array $user) use ($request): Response {
                $body = $request->json();
                if ($body === null) {
                    return Response::error(400, 'Expected a JSON object');
                }
                $applicantId = null;
                if (isset($body['applicant_id'])) {
                    $applicantId = (int) $body['applicant_id'];
                    $applicant = $this->catalog->find($applicantId);
                    if ($applicant === null) {
                        return Response::error(404, 'Applicant not found');
                    }
                    $features = $applicant['features'];
                } elseif (isset($body['features']) && is_array($body['features'])) {
                    /** @var array<string, mixed> $features */
                    $features = $body['features'];
                } else {
                    return Response::error(422, 'Send applicant_id or a features object');
                }
                $scored = $this->predictions->score($features);
                if (!$scored['ok']) {
                    return Response::error($scored['status'], $scored['error'], $scored['detail']);
                }
                $saved = $this->predictions->save($user['id'], $applicantId, $features, $scored['result']);

                return Response::json($saved + ['disclaimer' => $scored['result']['disclaimer'] ?? null], 201);
            }
        ));

        $r->add('GET', '/api/predictions', fn (Request $request): Response => $this->withUser(
            $request,
            fn (array $user): Response => Response::json(['data' => $this->predictions->listForUser($user['id'])])
        ));

        $r->add('GET', '/api/predictions/{id}', fn (Request $request, array $params): Response => $this->withUser(
            $request,
            function (array $user) use ($params): Response {
                $found = ctype_digit((string) $params['id'])
                    ? $this->predictions->find($user['id'], (int) $params['id'])
                    : null;

                return $found === null ? Response::error(404, 'Prediction not found') : Response::json($found);
            }
        ));
    }

    /**
     * Run $handler with the logged-in user, or answer 401.
     *
     * @param callable(array{id: int, name: string, email: string}): Response $handler
     */
    private function withUser(Request $request, callable $handler): Response
    {
        $user = $this->auth->userForToken($request->bearerToken());

        return $user === null ? Response::error(401, 'Login required') : $handler($user);
    }
}
