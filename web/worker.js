// Web Worker: runs the Python simulation with Pyodide, off the page's main thread,
// so the interface stays responsive while a simulation runs.
//
// Messages in : {id, type: "preview" | "run", params}
// Messages out: {type: "status", text} | {type: "ready", versions} | {type: "fatal", message}
//               {id, type: "result", kind, data} | {id, type: "error", message}

let bridge = null;

async function fetchText(path) {
  const res = await fetch(path);
  if (!res.ok) throw new Error(`Could not load ${path} (HTTP ${res.status})`);
  return res.text();
}

async function init() {
  const deps = JSON.parse(await fetchText("browser-dependencies.json"));
  const { version, indexURL, packages } = deps.pyodide;

  postMessage({ type: "status", text: `Loading Python (Pyodide ${version})…` });
  importScripts(indexURL + "pyodide.js");
  const pyodide = await loadPyodide({ indexURL });

  postMessage({ type: "status", text: `Loading ${packages.join(" and ")}…` });
  await pyodide.loadPackage(packages);

  // Copy the simulation package (glacier_thermal/) and the bridge into Pyodide's file system.
  postMessage({ type: "status", text: "Loading the glacier_thermal simulation package…" });
  const root = "/home/pyodide";
  const manifest = JSON.parse(await fetchText("glacier_thermal/manifest.json"));
  pyodide.FS.mkdirTree(`${root}/glacier_thermal`);
  for (const file of manifest.files) {
    pyodide.FS.writeFile(`${root}/glacier_thermal/${file}`, await fetchText(`glacier_thermal/${file}`));
  }
  pyodide.FS.writeFile(`${root}/bridge.py`, await fetchText("bridge.py"));
  pyodide.runPython(`import sys; sys.path.insert(0, "${root}")`);

  bridge = pyodide.pyimport("bridge");
  postMessage({ type: "ready", versions: JSON.parse(bridge.versions()) });
}

const ready = init().catch((err) => {
  postMessage({ type: "fatal", message: String(err && err.message ? err.message : err) });
  throw err;
});

// Python errors arrive with a full traceback; the last line is the useful message.
function lastLine(msg) {
  const lines = String(msg).trim().split("\n").filter((l) => l.trim());
  return lines[lines.length - 1] || String(msg);
}

onmessage = async (event) => {
  const { id, type, params } = event.data;
  try {
    await ready;
    const out = bridge[type](JSON.stringify(params));
    postMessage({ id, type: "result", kind: type, data: JSON.parse(out) });
  } catch (err) {
    postMessage({ id, type: "error", message: lastLine(err && err.message ? err.message : err) });
  }
};
