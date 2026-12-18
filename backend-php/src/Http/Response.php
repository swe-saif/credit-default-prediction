<?php

declare(strict_types=1);

namespace App\Http;

/**
 * A JSON response (or an empty one for 204).
 */
final class Response
{
    /**
     * @param array<string, mixed>|list<mixed>|null $body
     * @param array<string, string>                 $headers
     */
    public function __construct(
        public readonly int $status,
        public readonly ?array $body = null,
        public array $headers = [],
    ) {
    }

    /**
     * @param array<string, mixed>|list<mixed> $body
     */
    public static function json(array $body, int $status = 200): self
    {
        return new self($status, $body, ['Content-Type' => 'application/json']);
    }

    public static function error(int $status, string $message, mixed $detail = null): self
    {
        $body = ['error' => $message];
        if ($detail !== null) {
            $body['detail'] = $detail;
        }

        return self::json($body, $status);
    }

    public static function noContent(): self
    {
        return new self(204);
    }

    public function withHeader(string $name, string $value): self
    {
        $this->headers[$name] = $value;

        return $this;
    }

    public function send(): void
    {
        http_response_code($this->status);
        foreach ($this->headers as $name => $value) {
            header($name . ': ' . $value);
        }
        if ($this->body !== null) {
            echo json_encode($this->body, JSON_UNESCAPED_SLASHES | JSON_PRESERVE_ZERO_FRACTION);
        }
    }
}
