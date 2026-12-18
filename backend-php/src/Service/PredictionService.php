<?php

declare(strict_types=1);

namespace App\Service;

use App\Database;
use App\Ml\MlClient;

/**
 * Sends inputs to the Python model service and saves each result for the user who asked for it.
 */
final class PredictionService
{
    public function __construct(private readonly Database $db, private readonly MlClient $ml)
    {
    }

    /**
     * Call the model. Returns the model's answer, or an error with the HTTP status to send back.
     *
     * @param array<string, mixed> $features
     * @return array{ok: true, result: array<string, mixed>}|array{ok: false, status: int, error: string, detail: mixed}
     */
    public function score(array $features): array
    {
        $problems = Features::problems($features);
        if ($problems !== []) {
            return ['ok' => false, 'status' => 422, 'error' => 'Invalid input', 'detail' => $problems];
        }
        $response = $this->ml->predict($features);
        if ($response['status'] === 0) {
            return ['ok' => false, 'status' => 503, 'error' => 'Model service unavailable', 'detail' => null];
        }
        if ($response['status'] === 400) {
            return [
                'ok' => false,
                'status' => 422,
                'error' => 'Invalid input',
                'detail' => $response['body']['detail'] ?? $response['body']['error'] ?? null,
            ];
        }
        if ($response['status'] !== 200 || !isset($response['body']['probability'])) {
            return ['ok' => false, 'status' => 502, 'error' => 'Model service error', 'detail' => null];
        }

        return ['ok' => true, 'result' => $response['body']];
    }

    /**
     * @param array<string, mixed> $features
     * @param array<string, mixed> $result the model's answer from score()
     * @return array<string, mixed>
     */
    public function save(int $userId, ?int $applicantId, array $features, array $result): array
    {
        $statement = $this->db->pdo->prepare(
            'INSERT INTO predictions (user_id, applicant_id, features, prediction, label, probability, threshold,
             model_version, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)'
        );
        $statement->execute([
            $userId,
            $applicantId,
            json_encode($features, JSON_PRESERVE_ZERO_FRACTION),
            (int) $result['prediction'],
            (string) $result['label'],
            (float) $result['probability'],
            (float) $result['threshold'],
            (string) ($result['model_version'] ?? 'unknown'),
            gmdate('c'),
        ]);

        return $this->find($userId, (int) $this->db->pdo->lastInsertId()) ?? [];
    }

    /**
     * @return list<array<string, mixed>>
     */
    public function listForUser(int $userId): array
    {
        $statement = $this->db->pdo->prepare('SELECT * FROM predictions WHERE user_id = ? ORDER BY id DESC');
        $statement->execute([$userId]);

        return array_map([self::class, 'present'], $statement->fetchAll());
    }

    /**
     * @return array<string, mixed>|null null when the prediction does not exist or belongs to another user
     */
    public function find(int $userId, int $id): ?array
    {
        $statement = $this->db->pdo->prepare('SELECT * FROM predictions WHERE id = ? AND user_id = ?');
        $statement->execute([$id, $userId]);
        $row = $statement->fetch();

        return is_array($row) ? self::present($row) : null;
    }

    /**
     * @param array<string, mixed> $row
     * @return array<string, mixed>
     */
    private static function present(array $row): array
    {
        return [
            'id' => (int) $row['id'],
            'applicant_id' => $row['applicant_id'] === null ? null : (int) $row['applicant_id'],
            'features' => json_decode((string) $row['features'], true),
            'prediction' => (int) $row['prediction'],
            'label' => (string) $row['label'],
            'probability' => (float) $row['probability'],
            'threshold' => (float) $row['threshold'],
            'model_version' => (string) $row['model_version'],
            'created_at' => (string) $row['created_at'],
        ];
    }
}
