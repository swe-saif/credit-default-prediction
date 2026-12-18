<?php

declare(strict_types=1);

namespace App\Http;

/**
 * One HTTP request. Built from PHP globals in production and by hand in the tests.
 */
final class Request
{
    /**
     * @param array<string, string> $headers header names in lower case
     * @param array<string, mixed>  $query
     */
    public function __construct(
        public readonly string $method,
        public readonly string $path,
        public readonly array $headers = [],
        public readonly array $query = [],
        public readonly string $rawBody = '',
    ) {
    }

    public static function fromGlobals(): self
    {
        $headers = [];
        foreach ($_SERVER as $key => $value) {
            if (str_starts_with((string) $key, 'HTTP_')) {
                $headers[strtolower(str_replace('_', '-', substr((string) $key, 5)))] = (string) $value;
            }
        }
        if (isset($_SERVER['CONTENT_TYPE'])) {
            $headers['content-type'] = (string) $_SERVER['CONTENT_TYPE'];
        }
        $path = parse_url((string) ($_SERVER['REQUEST_URI'] ?? '/'), PHP_URL_PATH);

        return new self(
            strtoupper((string) ($_SERVER['REQUEST_METHOD'] ?? 'GET')),
            is_string($path) ? $path : '/',
            $headers,
            $_GET,
            (string) file_get_contents('php://input'),
        );
    }

    public function header(string $name): ?string
    {
        return $this->headers[strtolower($name)] ?? null;
    }

    /**
     * The JSON body as an object (associative array), or null when the body is not a JSON object.
     *
     * @return array<string, mixed>|null
     */
    public function json(): ?array
    {
        $data = json_decode($this->rawBody, true);
        if (!is_array($data) || ($data !== [] && array_is_list($data))) {
            return null;
        }

        /** @var array<string, mixed> $data */
        return $data;
    }

    public function bearerToken(): ?string
    {
        $header = $this->header('authorization') ?? '';
        if (preg_match('/^Bearer\s+([A-Za-z0-9]+)$/', $header, $match) === 1) {
            return $match[1];
        }

        return null;
    }
}
