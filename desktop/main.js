// meshmog desktop: starts the local hub (unless one is already running) and
// shows its browser app in a window. All the real work lives in the Go binary.
const { app, BrowserWindow, Menu, shell, dialog } = require("electron");
const { spawn } = require("child_process");
const fs = require("fs");
const http = require("http");
const path = require("path");

const HUB = "http://127.0.0.1:9440";
let hub = null; // child process, only when this app started it
let win = null;
let tail = "";

function ping() {
  return new Promise((resolve) => {
    const req = http.get(HUB + "/api/state", { timeout: 1500 }, (res) => {
      res.resume();
      resolve(res.statusCode === 200);
    });
    req.on("error", () => resolve(false));
    req.on("timeout", () => { req.destroy(); resolve(false); });
  });
}

function findBinary() {
  const home = app.getPath("home");
  const candidates = [
    path.join(process.resourcesPath || "", "bin", "meshmog"),
    path.join(__dirname, "bin", "meshmog"),
    path.join(home, ".local", "bin", "meshmog"),
    path.join(home, "go", "bin", "meshmog"),
    "/usr/local/bin/meshmog",
    "/opt/homebrew/bin/meshmog",
  ];
  return candidates.find((p) => { try { fs.accessSync(p, fs.constants.X_OK); return true; } catch { return false; } });
}

async function startHub() {
  if (await ping()) return; // a hub from the terminal is already up; use it
  const bin = findBinary();
  if (!bin) throw new Error("Could not find the meshmog binary.");
  hub = spawn(bin, ["up", "--no-open"], { stdio: ["ignore", "pipe", "pipe"] });
  const keep = (b) => { tail = (tail + b.toString()).slice(-4000); };
  hub.stdout.on("data", keep);
  hub.stderr.on("data", keep);
  let exited = false;
  hub.on("exit", () => { exited = true; hub = null; });
  // First run downloads the llama.cpp engine, so allow a few minutes.
  for (let i = 0; i < 600; i++) {
    if (await ping()) return;
    if (exited) throw new Error("meshmog stopped while starting.\n\n" + tail.trim().split("\n").slice(-8).join("\n"));
    await new Promise((r) => setTimeout(r, 500));
  }
  throw new Error("meshmog did not come up in time.");
}

function stopHub() {
  if (hub) { try { hub.kill("SIGTERM"); } catch {} hub = null; }
}

function createWindow() {
  win = new BrowserWindow({
    width: 1100, height: 780, minWidth: 560, minHeight: 400,
    backgroundColor: "#1a1a1a", title: "meshmog",
    webPreferences: { contextIsolation: true, nodeIntegration: false, sandbox: true },
  });
  win.loadFile(path.join(__dirname, "splash.html"));
  // Links to anywhere but the hub open in the real browser.
  const external = (url) => !url.startsWith(HUB) && !url.startsWith("file:");
  win.webContents.setWindowOpenHandler(({ url }) => { if (external(url)) shell.openExternal(url); return { action: "deny" }; });
  win.webContents.on("will-navigate", (e, url) => { if (external(url)) { e.preventDefault(); shell.openExternal(url); } });
  win.on("closed", () => { win = null; });
}

async function boot() {
  createWindow();
  try {
    await startHub();
    if (win) win.loadURL(HUB);
  } catch (err) {
    dialog.showErrorBox("meshmog could not start", String(err.message || err));
    app.quit();
  }
}

if (!app.requestSingleInstanceLock()) {
  app.quit();
} else {
  app.on("second-instance", () => { if (win) { if (win.isMinimized()) win.restore(); win.focus(); } });
  app.whenReady().then(() => {
    Menu.setApplicationMenu(Menu.buildFromTemplate([
      ...(process.platform === "darwin" ? [{ role: "appMenu" }] : []),
      { role: "editMenu" }, { role: "viewMenu" }, { role: "windowMenu" },
      { role: "help", submenu: [
        { label: "meshmog website", click: () => shell.openExternal("https://meshmog.pdl.wtf") },
        { label: "Source on GitHub", click: () => shell.openExternal("https://github.com/jcpsimmons/meshmog") },
      ] },
    ]));
    boot();
  });
  app.on("activate", () => { if (!win) { createWindow(); ping().then((ok) => ok && win && win.loadURL(HUB)); } });
  // Closing the window keeps lending on macOS, like any Mac app. Quitting stops
  // the hub this app started. A hub started from a terminal is left alone.
  app.on("window-all-closed", () => { if (process.platform !== "darwin") app.quit(); });
  app.on("before-quit", stopHub);
  process.on("exit", stopHub);
}
