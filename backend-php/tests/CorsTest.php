<?php

declare(strict_types=1);

namespace App\Tests;

final class CorsTest extends ApiTestCase
{
    public function testPreflightFromAllowedOrigin(): void
    {
        $response = $this->call('OPTIONS', '/api/predictions', null, ['Origin' => 'http://localhost:4200']);

        self::assertSame(204, $response->status);
        self::assertSame('http://localhost:4200', $response->headers['Access-Control-Allow-Origin']);
        self::assertStringContainsString('Authorization', $response->headers['Access-Control-Allow-Headers']);
    }

    public function testOtherOriginsGetNoCorsHeaders(): void
    {
        $response = $this->call('GET', '/api/health', null, ['Origin' => 'https://evil.example']);

        self::assertSame(200, $response->status);
        self::assertArrayNotHasKey('Access-Control-Allow-Origin', $response->headers);
    }
}
