const fs = require("node:fs");
const path = require("node:path");

const frontendRoot = path.resolve(__dirname, "..");
const buildRoot = path.join(frontendRoot, ".next");
const standaloneRoot = path.join(buildRoot, "standalone");

if (!fs.existsSync(path.join(standaloneRoot, "server.js"))) {
  throw new Error("Next.js standalone server was not generated; check next.config.js output mode.");
}

const assets = [
  [path.join(frontendRoot, "public"), path.join(standaloneRoot, "public")],
  [path.join(buildRoot, "static"), path.join(standaloneRoot, ".next", "static")],
];

for (const [source, destination] of assets) {
  if (!fs.existsSync(source)) continue;
  fs.mkdirSync(path.dirname(destination), { recursive: true });
  fs.cpSync(source, destination, { recursive: true, force: true });
}
