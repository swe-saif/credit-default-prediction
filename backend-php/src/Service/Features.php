<?php

declare(strict_types=1);

namespace App\Service;

/**
 * The 15 inputs of the deployed LightGBM model (credit_risk/export_model.py, DEPLOY_FEATURES).
 * The Python model service checks ranges and categories; PHP checks the field names and types.
 */
final class Features
{
    public const CATEGORICAL = ['NAME_EDUCATION_TYPE'];

    public const NAMES = [
        'EXT_SOURCE_3', 'EXT_SOURCE_2', 'EXT_SOURCE_1', 'DAYS_EMPLOYED', 'DAYS_BIRTH',
        'AMT_CREDIT', 'AMT_GOODS_PRICE', 'AMT_ANNUITY', 'NAME_EDUCATION_TYPE', 'DAYS_ID_PUBLISH',
        'BUREAU_DAYS_CREDIT_MAX', 'BUREAU_AMT_CREDIT_SUM_DEBT_MEAN', 'OWN_CAR_AGE',
        'BUREAU_DAYS_CREDIT_ENDDATE_MAX', 'BUREAU_AMT_CREDIT_MAX_OVERDUE_SUM',
    ];

    /**
     * Problems with a feature object; an empty list means it can be sent to the model service.
     *
     * @param array<string, mixed> $features
     * @return list<string>
     */
    public static function problems(array $features): array
    {
        $problems = [];
        foreach (array_diff(self::NAMES, array_keys($features)) as $missing) {
            $problems[] = "$missing is missing";
        }
        foreach (array_diff(array_keys($features), self::NAMES) as $extra) {
            $problems[] = "$extra is not a model input";
        }
        foreach ($features as $name => $value) {
            if (!in_array($name, self::NAMES, true) || $value === null || $value === '') {
                continue;
            }
            $categorical = in_array($name, self::CATEGORICAL, true);
            if ($categorical && !is_string($value)) {
                $problems[] = "$name must be text";
            } elseif (!$categorical && (!is_int($value) && !is_float($value))) {
                $problems[] = "$name must be a number";
            }
        }

        return $problems;
    }
}
