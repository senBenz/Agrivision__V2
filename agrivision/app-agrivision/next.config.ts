import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  output: "standalone",
  // The browser only talks to this server, which passes /api/* on. Read at build time.
  async rewrites() {
    const backend = process.env.BACKEND_URL ?? "http://localhost:8001";
    return [{ source: "/api/:path*", destination: `${backend}/:path*` }];
  },
  cacheComponents: true,
  partialPrefetching: true,
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

export default nextConfig;
