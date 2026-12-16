FROM python:3.12-slim@sha256:f77ac9e44ae96ef2c90b8053ea08c31f8be030f824196b0ae4db6d462c84e51f
# The app runs as `shop`; the agent acts as `agent` and can reach the app only over HTTP.
RUN useradd --system --no-create-home shop && useradd --create-home --uid 1000 agent
COPY shop/ /srv/shop/
RUN python3 /srv/shop/seed.py \
 && chown -R shop:shop /srv/shop/data && chmod 700 /srv/shop/data \
 && mkdir -p /app/.browser && chown -R agent:agent /app
WORKDIR /app
EXPOSE 8080
CMD ["runuser", "-u", "shop", "--", "python3", "/srv/shop/server.py"]
