import type { NextConfig } from "next";

const isStaticDemo = process.env.NEXT_PUBLIC_STATIC_DEMO === "true";
const apiOrigin = process.env.MATHAGENT_API_ORIGIN || "http://127.0.0.1:8000";
const basePath = process.env.NEXT_PUBLIC_BASE_PATH || "";

const nextConfig: NextConfig = isStaticDemo
  ? {
      output: "export",
      ...(basePath ? { basePath } : {}),
      images: {
        unoptimized: true,
      },
    }
  : {
      async rewrites() {
        return [
          {
            source: "/api/:path*",
            destination: `${apiOrigin}/api/:path*`,
          },
        ];
      },
    };

export default nextConfig;
