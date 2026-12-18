<?php

declare(strict_types=1);

namespace App\Service;

use App\Database;

/**
 * Registration, login and bearer-token sessions. Passwords are stored with password_hash();
 * tokens are random and only their SHA-256 hash is stored.
 */
final class AuthService
{
    public function __construct(private readonly Database $db, private readonly int $tokenTtlSeconds)
    {
    }

    /**
     * @return array{id: int, name: string, email: string}
     */
    public function register(string $name, string $email, string $password): array
    {
        $statement = $this->db->pdo->prepare(
            'INSERT INTO users (name, email, password_hash, created_at) VALUES (?, ?, ?, ?)'
        );
        $statement->execute([$name, strtolower($email), password_hash($password, PASSWORD_DEFAULT), gmdate('c')]);

        return ['id' => (int) $this->db->pdo->lastInsertId(), 'name' => $name, 'email' => strtolower($email)];
    }

    public function emailExists(string $email): bool
    {
        $statement = $this->db->pdo->prepare('SELECT 1 FROM users WHERE email = ?');
        $statement->execute([strtolower($email)]);

        return $statement->fetchColumn() !== false;
    }

    /**
     * @return array{id: int, name: string, email: string}|null null when the email or password is wrong
     */
    public function verify(string $email, string $password): ?array
    {
        $statement = $this->db->pdo->prepare('SELECT id, name, email, password_hash FROM users WHERE email = ?');
        $statement->execute([strtolower($email)]);
        $row = $statement->fetch();
        if (!is_array($row) || !password_verify($password, (string) $row['password_hash'])) {
            return null;
        }

        return ['id' => (int) $row['id'], 'name' => (string) $row['name'], 'email' => (string) $row['email']];
    }

    public function issueToken(int $userId): string
    {
        $token = bin2hex(random_bytes(32));
        $statement = $this->db->pdo->prepare('INSERT INTO tokens (token_hash, user_id, expires_at) VALUES (?, ?, ?)');
        $statement->execute([hash('sha256', $token), $userId, time() + $this->tokenTtlSeconds]);

        return $token;
    }

    /**
     * @return array{id: int, name: string, email: string}|null
     */
    public function userForToken(?string $token): ?array
    {
        if ($token === null) {
            return null;
        }
        $statement = $this->db->pdo->prepare(
            'SELECT u.id, u.name, u.email FROM tokens t JOIN users u ON u.id = t.user_id
             WHERE t.token_hash = ? AND t.expires_at > ?'
        );
        $statement->execute([hash('sha256', $token), time()]);
        $row = $statement->fetch();
        if (!is_array($row)) {
            return null;
        }

        return ['id' => (int) $row['id'], 'name' => (string) $row['name'], 'email' => (string) $row['email']];
    }

    public function revoke(string $token): void
    {
        $this->db->pdo->prepare('DELETE FROM tokens WHERE token_hash = ?')->execute([hash('sha256', $token)]);
    }
}
