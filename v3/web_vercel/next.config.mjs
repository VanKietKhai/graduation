/** Static site: `next build` writes out/ (Vercel picks it up). No server, no models. */
const nextConfig = { output: "export", images: { unoptimized: true }, trailingSlash: true };
export default nextConfig;
