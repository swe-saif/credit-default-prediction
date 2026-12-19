<?php

declare(strict_types=1);

namespace App;

/**
 * Runtime settings, read from environment variables (see .env.example at the repository root).
 */
final class Config
{
    /**
     * @param list<string> $corsOrigins
     */
    public function __construct(
        public readonly string $dbPath,
        public readonly string $mlServiceUrl,
        public readonly array $corsOrigins,
        public readonly string $catalogCsv,
        public readonly int $tokenTtlSeconds = 86400,
    ) {
    }

    public static function fromEnvironment(): self
    {
        $origins = array_values(array_filter(array_map(
            'trim',
            explode(',', self::env('CORS_ALLOWED_ORIGINS', 'http://localhost:4200'))
        )));

        return new self(
            dbPath: self::env('DB_PATH', __DIR__ . '/../var/app.sqlite'),
            mlServiceUrl: rtrim(self::env('ML_SERVICE_URL', 'http://127.0.0.1:5000'), '/'),
            corsOrigins: $origins,
            catalogCsv: self::env('CATALOG_CSV', __DIR__ . '/../../dataset/applicants_catalog.csv'),
            tokenTtlSeconds: (int) self::env('TOKEN_TTL_SECONDS', '86400'),
        );
    }

    private static function env(string $name, string $default): string
    {
        $value = getenv($name);

        return $value === false || $value === '' ? $default : $value;
    }
}
