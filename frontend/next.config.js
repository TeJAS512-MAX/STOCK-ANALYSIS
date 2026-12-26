/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: true,
  output: 'standalone',
  allowedDevOrigins: ['localhost', '127.0.0.1'],
  env: {
    ...(process.env.NEXT_PUBLIC_API_URL ? { NEXT_PUBLIC_API_URL: process.env.NEXT_PUBLIC_API_URL } : {}),
    ...(process.env.NEXT_PUBLIC_WS_URL ? { NEXT_PUBLIC_WS_URL: process.env.NEXT_PUBLIC_WS_URL } : {}),
  },
}

module.exports = nextConfig
