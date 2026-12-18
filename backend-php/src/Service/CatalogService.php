<?php

declare(strict_types=1);

namespace App\Service;

use App\Database;
use RuntimeException;

/**
 * The applicant catalog: a sample of real (anonymised) Home Credit applicants from dataset/applicants_catalog.csv,
 * each with the 15 model inputs and the true outcome (TARGET) for comparison.
 */
final class CatalogService
{
    public function __construct(private readonly Database $db)
    {
    }

    /**
     * Load the CSV into the database once; later calls do nothing while the table has rows.
     *
     * @return int number of applicants imported
     */
    public function importIfEmpty(string $csvPath): int
    {
        if ((int) $this->db->pdo->query('SELECT COUNT(*) FROM applicants')->fetchColumn() > 0) {
            return 0;
        }
        if (!is_file($csvPath)) {
            return 0;
        }
        $handle = fopen($csvPath, 'r');
        if ($handle === false) {
            throw new RuntimeException("Cannot read $csvPath");
        }
        $header = fgetcsv($handle, escape: '');
        if ($header === false || !in_array('SK_ID_CURR', $header, true)) {
            fclose($handle);
            throw new RuntimeException("$csvPath has no SK_ID_CURR column");
        }
        $insert = $this->db->pdo->prepare(
            'INSERT OR IGNORE INTO applicants (sk_id_curr, actual_default, features) VALUES (?, ?, ?)'
        );
        $count = 0;
        $this->db->pdo->beginTransaction();
        while (($row = fgetcsv($handle, escape: '')) !== false) {
            if (count($row) !== count($header)) {
                continue;
            }
            $record = array_combine($header, $row);
            $features = [];
            foreach (Features::NAMES as $name) {
                $features[$name] = self::value($name, $record[$name] ?? '');
            }
            $target = $record['TARGET'] ?? '';
            $insert->execute([
                (int) $record['SK_ID_CURR'],
                $target === '' ? null : (int) $target,
                json_encode($features, JSON_PRESERVE_ZERO_FRACTION),
            ]);
            $count++;
        }
        $this->db->pdo->commit();
        fclose($handle);

        return $count;
    }

    /**
     * @return array{data: list<array<string, mixed>>, page: int, per_page: int, total: int}
     */
    public function list(int $page, int $perPage): array
    {
        $page = max(1, $page);
        $perPage = min(100, max(1, $perPage));
        $total = (int) $this->db->pdo->query('SELECT COUNT(*) FROM applicants')->fetchColumn();
        $statement = $this->db->pdo->prepare('SELECT * FROM applicants ORDER BY id LIMIT ? OFFSET ?');
        $statement->execute([$perPage, ($page - 1) * $perPage]);
        $data = [];
        foreach ($statement->fetchAll() as $row) {
            $data[] = self::summary($row);
        }

        return ['data' => $data, 'page' => $page, 'per_page' => $perPage, 'total' => $total];
    }

    /**
     * @return array<string, mixed>|null
     */
    public function find(int $id): ?array
    {
        $statement = $this->db->pdo->prepare('SELECT * FROM applicants WHERE id = ?');
        $statement->execute([$id]);
        $row = $statement->fetch();
        if (!is_array($row)) {
            return null;
        }

        return self::summary($row) + ['features' => self::features($row)];
    }

    /**
     * @param array<string, mixed> $row
     * @return array<string, mixed>
     */
    public static function features(array $row): array
    {
        $features = json_decode((string) $row['features'], true);

        /** @var array<string, mixed> */
        return is_array($features) ? $features : [];
    }

    /**
     * @param array<string, mixed> $row
     * @return array<string, mixed>
     */
    private static function summary(array $row): array
    {
        $features = self::features($row);
        $daysBirth = $features['DAYS_BIRTH'] ?? null;

        return [
            'id' => (int) $row['id'],
            'sk_id_curr' => (int) $row['sk_id_curr'],
            'education' => $features['NAME_EDUCATION_TYPE'] ?? null,
            'age_years' => is_numeric($daysBirth) ? (int) floor(-$daysBirth / 365.25) : null,
            'amt_credit' => $features['AMT_CREDIT'] ?? null,
            'amt_annuity' => $features['AMT_ANNUITY'] ?? null,
            'actual_default' => $row['actual_default'] === null ? null : (int) $row['actual_default'],
        ];
    }

    private static function value(string $name, string $raw): float|string|null
    {
        if ($raw === '') {
            return null;
        }

        return in_array($name, Features::CATEGORICAL, true) ? $raw : (float) $raw;
    }
}
