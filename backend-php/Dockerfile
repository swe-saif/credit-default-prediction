# syntax=docker/dockerfile:1
# PHP backend: Apache + mod_php serving public/index.php, with Composer dependencies installed at build time.
# Build from compose.yaml (it supplies the "dataset" build context for the applicant catalog).

ARG PHP_VERSION=8.3

# ---- Stage 1: Composer dependencies (production only, optimised autoloader) ----
FROM php:${PHP_VERSION}-apache AS vendor
COPY --from=composer:2 /usr/bin/composer /usr/bin/composer
WORKDIR /app
COPY composer.json composer.lock* ./
RUN composer install --no-dev --no-interaction --no-progress --prefer-dist --no-scripts --no-autoloader
COPY src/ src/
RUN composer dump-autoload --no-dev --optimize --classmap-authoritative

# ---- Stage 2: runtime image ----
FROM php:${PHP_VERSION}-apache

LABEL org.opencontainers.image.title="credit-default-backend-php" \
      org.opencontainers.image.description="PHP REST API: users, applicant catalog, predictions via ml-service" \
      org.opencontainers.image.source="https://github.com/swe-saif/credit-default-prediction"

# Front-controller routing and the virtual host (logs go to the container's stdout/stderr).
RUN a2enmod rewrite headers \
    && printf "ServerName localhost\nServerTokens Prod\n" > /etc/apache2/conf-available/hardening.conf \
    && a2enconf hardening
COPY docker/apache-vhost.conf /etc/apache2/sites-available/000-default.conf
RUN mv "$PHP_INI_DIR/php.ini-production" "$PHP_INI_DIR/php.ini"

WORKDIR /var/www/html
COPY --from=vendor /app/vendor/ vendor/
COPY composer.json ./
COPY public/ public/
COPY src/ src/
# The applicant catalog (dataset/applicants_catalog.csv), from the "dataset" build context in compose.yaml.
COPY --from=dataset applicants_catalog.csv /var/www/data/applicants_catalog.csv

# SQLite lives in var/ (a named volume in compose.yaml); Apache's www-data user must be able to write it.
RUN mkdir -p var && chown -R www-data:www-data var

ENV DB_PATH=/var/www/html/var/app.sqlite \
    CATALOG_CSV=/var/www/data/applicants_catalog.csv \
    ML_SERVICE_URL=http://ml-service:5000 \
    CORS_ALLOWED_ORIGINS=http://localhost

EXPOSE 80
HEALTHCHECK --interval=15s --timeout=5s --start-period=10s --retries=5 \
    CMD curl -fsS http://localhost/api/health || exit 1
