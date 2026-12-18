<?php

declare(strict_types=1);

namespace App\Tests;

use App\App;
use App\Config;
use App\Database;
use App\Http\Request;
use App\Http\Response;
use PHPUnit\Framework\TestCase;

/**
 * Builds the app on an in-memory database with the fake model service, and sends requests to it directly.
 */
abstract class ApiTestCase extends TestCase
{
    protected App $app;
    protected FakeMlClient $ml;

    protected function setUp(): void
    {
        $this->ml = new FakeMlClient();
        $config = new Config(':memory:', 'http://ml-service:5000', ['http://localhost:4200'], __DIR__ . '/fixtures/catalog.csv');
        $this->app = new App($config, new Database(':memory:'), $this->ml);
    }

    /**
     * @param array<string, mixed>|null  $body
     * @param array<string, string>      $headers
     * @param array<string, mixed>       $query
     */
    protected function call(string $method, string $path, ?array $body = null, array $headers = [], array $query = []): Response
    {
        $raw = $body === null ? '' : (string) json_encode($body);

        return $this->app->handle(new Request($method, $path, array_change_key_case($headers), $query, $raw));
    }

    /** Register a user and return the bearer token. */
    protected function login(string $email = 'saif@example.com'): string
    {
        $response = $this->call('POST', '/api/auth/register', ['name' => 'Saif', 'email' => $email, 'password' => 'secret123']);
        self::assertSame(201, $response->status);

        return (string) $response->body['token'];
    }

    /** @return array<string, string> */
    protected function bearer(string $token): array
    {
        return ['Authorization' => 'Bearer ' . $token];
    }
}
