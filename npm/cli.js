#!/usr/bin/env node
import { spawn } from "node:child_process";
import { command } from "./index.js";

const [program, first] = command();
spawn(program, [...first, ...process.argv.slice(2)], { stdio: "inherit" })
  .on("error", () => {
    console.error("Install uv first: https://docs.astral.sh/uv/");
    process.exitCode = 1;
  })
  .on("close", (code) => { process.exitCode = code ?? 1; });
