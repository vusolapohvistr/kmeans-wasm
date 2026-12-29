import { readFileSync, writeFileSync } from "node:fs";
import { Plugin } from "release-it";

function findPackageVersionLine(lines, file) {
  let inPackage = false;
  for (let index = 0; index < lines.length; index += 1) {
    const line = lines[index];
    const section = /^\s*\[([^\]]+)\]\s*(?:#.*)?$/.exec(line);
    if (section) {
      inPackage = section[1].trim() === "package";
      continue;
    }
    if (inPackage) {
      const match = /^(\s*version\s*=\s*")([^"]+)(".*)$/.exec(line);
      if (match) {
        return { index, match };
      }
    }
  }
  throw new Error(`Could not find [package] version in ${file}`);
}

export default class CargoBumper extends Plugin {
  getLatestVersion() {
    const file = this.options.file ?? "Cargo.toml";
    const lines = readFileSync(file, "utf8").split(/\r?\n/);
    const { match } = findPackageVersionLine(lines, file);
    return match[2];
  }

  bump(version) {
    const file = this.options.file ?? "Cargo.toml";
    const { isDryRun } = this.config;
    this.log.exec(`Writing version ${version} to ${file}`, isDryRun);
    if (isDryRun) return;

    const data = readFileSync(file, "utf8");
    const eol = /\r\n/.test(data) ? "\r\n" : "\n";
    const lines = data.split(/\r?\n/);
    const { index, match } = findPackageVersionLine(lines, file);
    lines[index] = `${match[1]}${version}${match[3]}`;
    writeFileSync(file, lines.join(eol), "utf8");
  }
}
