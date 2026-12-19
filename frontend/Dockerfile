# syntax=docker/dockerfile:1
# Angular frontend: built with Node, served as static files by Nginx, which also forwards /api/* to the PHP backend.

# ---- Stage 1: production build ----
FROM node:22-alpine AS build
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY . .
RUN npx ng build --configuration production

# ---- Stage 2: Nginx ----
FROM nginx:1.27-alpine

LABEL org.opencontainers.image.title="credit-default-frontend" \
      org.opencontainers.image.description="Angular UI for the credit default research app" \
      org.opencontainers.image.source="https://github.com/swe-saif/credit-default-prediction"

# The official image runs envsubst on /etc/nginx/templates/*.template at start-up,
# so API_UPSTREAM (from compose.yaml / .env) decides where /api/* is proxied.
COPY docker/default.conf.template /etc/nginx/templates/default.conf.template
COPY --from=build /app/dist/frontend/browser/ /usr/share/nginx/html/

ENV API_UPSTREAM=http://backend-php:80

EXPOSE 80
HEALTHCHECK --interval=15s --timeout=5s --start-period=10s --retries=5 \
    CMD wget -qO- http://127.0.0.1/healthz || exit 1
