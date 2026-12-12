/**
 * Runs the trained YOLO model in the browser with ONNX Runtime Web: on the GPU via WebGPU where
 * the browser supports it, otherwise on the CPU via WebAssembly.
 */
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.webgpu.min.mjs";

// multi-threading needs cross-origin isolation, which static hosts like GitHub Pages don't offer
if (!globalThis.crossOriginIsolated) ort.env.wasm.numThreads = 1;

export class Detector {
  constructor(session, names, size, backend) {
    Object.assign(this, { session, names, size, backend });
    this.canvas = new OffscreenCanvas(size, size);
    this.context = this.canvas.getContext("2d", { willReadFrequently: true });
  }

  /** Load `<base>.onnx` and the class names from `<base>.json`. */
  static async load(base) {
    const { names, imgsz } = await (await fetch(`${base}.json`)).json();
    const model = await (await fetch(`${base}.onnx`)).arrayBuffer();
    for (const backend of navigator.gpu ? ["webgpu", "wasm"] : ["wasm"]) {
      try {
        const session = await ort.InferenceSession.create(model, { executionProviders: [backend] });
        return new Detector(session, names, imgsz, backend);
      } catch (error) {
        console.warn(`Could not use ${backend}:`, error);
      }
    }
    throw new Error("The model could not be loaded in this browser.");
  }

  /**
   * Detect the cards in an image, video or canvas. Returns
   * `[{ card, score, box: [x0, y0, x1, y1] }]` in pixels of the source.
   */
  async detect(source, minScore = 0.5) {
    const width = source.videoWidth || source.naturalWidth || source.width;
    const height = source.videoHeight || source.naturalHeight || source.height;
    const { size } = this;

    // letterbox: scale to fit into the square input, pad the rest with gray (like Ultralytics)
    const scale = Math.min(size / width, size / height);
    const padX = (size - width * scale) / 2;
    const padY = (size - height * scale) / 2;
    this.context.fillStyle = "rgb(114, 114, 114)";
    this.context.fillRect(0, 0, size, size);
    this.context.drawImage(source, padX, padY, width * scale, height * scale);
    const { data: pixels } = this.context.getImageData(0, 0, size, size);

    const area = size * size;
    const input = new Float32Array(3 * area); // RGB channels one after another, values 0..1
    for (let i = 0; i < area; i++) {
      input[i] = pixels[4 * i] / 255;
      input[i + area] = pixels[4 * i + 1] / 255;
      input[i + 2 * area] = pixels[4 * i + 2] / 255;
    }
    const feeds = { [this.session.inputNames[0]]: new ort.Tensor("float32", input, [1, 3, size, size]) };
    const output = (await this.session.run(feeds))[this.session.outputNames[0]];

    // output: [1, 4 + classes, anchors] with box center, size and one score per class
    const [, rows, anchors] = output.dims;
    const values = output.data;
    const best = new Map(); // every card exists only once: keep its most confident box
    for (let a = 0; a < anchors; a++) {
      let classId = 0;
      let score = 0;
      for (let c = 4; c < rows; c++) {
        const value = values[c * anchors + a];
        if (value > score) [score, classId] = [value, c - 4];
      }
      if (score < minScore || score <= (best.get(classId)?.score ?? 0)) continue;
      const [cx, cy, w, h] = [0, 1, 2, 3].map((r) => values[r * anchors + a]);
      const box = [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2].map((v, i) =>
        Math.max(0, (v - (i % 2 ? padY : padX)) / scale),
      );
      best.set(classId, { card: this.names[classId], score, box });
    }
    return [...best.values()].sort((a, b) => b.score - a.score);
  }
}
