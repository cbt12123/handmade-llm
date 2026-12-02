FROM node:24-alpine AS build
WORKDIR /app/site
COPY site/package*.json ./
RUN npm ci --registry=https://registry.npmmirror.com
COPY site/ ./
COPY course/ /app/course/
ENV COURSE_ROOT=/app/course
ENV ASTRO_TELEMETRY_DISABLED=1
RUN npm run build

FROM nginx:stable-alpine
COPY site/nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /app/site/dist /usr/share/nginx/html
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s CMD wget -q -O /dev/null http://127.0.0.1/ || exit 1
EXPOSE 80
