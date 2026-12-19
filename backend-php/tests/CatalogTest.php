<?php

declare(strict_types=1);

namespace App\Tests;

final class CatalogTest extends ApiTestCase
{
    public function testListIsPaginated(): void
    {
        $response = $this->call('GET', '/api/applicants', null, [], ['page' => '1', 'per_page' => '2']);

        self::assertSame(200, $response->status);
        self::assertSame(3, $response->body['total']);
        self::assertCount(2, $response->body['data']);
        self::assertSame(100001, $response->body['data'][0]['sk_id_curr']);
        self::assertSame(43, $response->body['data'][0]['age_years']);
    }

    public function testDetailsHaveAllFifteenInputsWithBlanksAsNull(): void
    {
        $response = $this->call('GET', '/api/applicants/2');

        self::assertSame(200, $response->status);
        self::assertCount(15, $response->body['features']);
        self::assertNull($response->body['features']['EXT_SOURCE_1']);
        self::assertSame(1, $response->body['actual_default']);
        self::assertSame('Secondary / secondary special', $response->body['features']['NAME_EDUCATION_TYPE']);
    }

    public function testUnknownApplicantIs404(): void
    {
        self::assertSame(404, $this->call('GET', '/api/applicants/999')->status);
        self::assertSame(404, $this->call('GET', '/api/applicants/abc')->status);
    }

    public function testUnknownRouteAndWrongMethod(): void
    {
        self::assertSame(404, $this->call('GET', '/api/nothing-here')->status);
        self::assertSame(405, $this->call('DELETE', '/api/applicants')->status);
    }
}
