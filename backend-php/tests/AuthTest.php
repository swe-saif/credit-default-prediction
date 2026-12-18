<?php

declare(strict_types=1);

namespace App\Tests;

final class AuthTest extends ApiTestCase
{
    public function testRegisterReturnsUserAndToken(): void
    {
        $response = $this->call('POST', '/api/auth/register', ['name' => 'Saif', 'email' => 'Saif@Example.com', 'password' => 'secret123']);

        self::assertSame(201, $response->status);
        self::assertSame('saif@example.com', $response->body['user']['email']);
        self::assertMatchesRegularExpression('/^[a-f0-9]{64}$/', $response->body['token']);
        self::assertArrayNotHasKey('password_hash', $response->body['user']);
    }

    public function testRegisterRejectsBadInput(): void
    {
        $response = $this->call('POST', '/api/auth/register', ['name' => '', 'email' => 'not-an-email', 'password' => 'short']);

        self::assertSame(422, $response->status);
        self::assertCount(3, $response->body['detail']);
    }

    public function testDuplicateEmailIsRejected(): void
    {
        $this->login();
        $response = $this->call('POST', '/api/auth/register', ['name' => 'Other', 'email' => 'saif@example.com', 'password' => 'secret123']);

        self::assertSame(409, $response->status);
    }

    public function testLoginWithCorrectAndWrongPassword(): void
    {
        $this->login();

        $ok = $this->call('POST', '/api/auth/login', ['email' => 'saif@example.com', 'password' => 'secret123']);
        $wrong = $this->call('POST', '/api/auth/login', ['email' => 'saif@example.com', 'password' => 'wrong-pass']);

        self::assertSame(200, $ok->status);
        self::assertSame('Saif', $ok->body['user']['name']);
        self::assertSame(401, $wrong->status);
    }

    public function testMeNeedsAValidTokenAndLogoutRevokesIt(): void
    {
        $token = $this->login();

        self::assertSame(401, $this->call('GET', '/api/auth/me')->status);
        self::assertSame(401, $this->call('GET', '/api/auth/me', null, $this->bearer('abc123'))->status);
        self::assertSame(200, $this->call('GET', '/api/auth/me', null, $this->bearer($token))->status);

        self::assertSame(204, $this->call('POST', '/api/auth/logout', null, $this->bearer($token))->status);
        self::assertSame(401, $this->call('GET', '/api/auth/me', null, $this->bearer($token))->status);
    }
}
