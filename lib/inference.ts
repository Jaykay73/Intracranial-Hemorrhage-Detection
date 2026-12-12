import dicomParser from "dicom-parser";
import * as ort from "onnxruntime-web";

export const LABELS = [
  { key: "epidural", label: "Epidural" },
  { key: "intraparenchymal", label: "Intraparenchymal" },
  { key: "intraventricular", label: "Intraventricular" },
  { key: "subarachnoid", label: "Subarachnoid" },
  { key: "subdural", label: "Subdural" },
  { key: "any", label: "Any hemorrhage" },
] as const;

export type Prediction = { key: string; label: string; probability: number };
export type DicomPreview = { pixels: number[]; width: number; height: number };

type DecodedSlice = {
  hu: Float32Array;
  width: number;
  height: number;
};

function readSlice(file: File): Promise<DecodedSlice> {
  return file.arrayBuffer().then((buffer) => {
    const bytes = new Uint8Array(buffer);
    let data: dicomParser.DataSet;
    try {
      data = dicomParser.parseDicom(bytes);
    } catch {
      throw new Error("This file could not be read as a DICOM slice.");
    }
    const transferSyntax = (data.string("x00020010") ?? "1.2.840.10008.1.2.1").replace(/\0/g, "").trim();
    if (!["1.2.840.10008.1.2", "1.2.840.10008.1.2.1", "1.2.840.10008.1.2.2"].includes(transferSyntax)) {
      throw new Error("This slice uses a compressed transfer syntax. Export an uncompressed Explicit or Implicit VR DICOM to run it here.");
    }
    const width = data.uint16("x00280011");
    const height = data.uint16("x00280010");
    const samplesPerPixel = data.uint16("x00280002") ?? 1;
    const frames = Number.parseInt(data.string("x00280008") ?? "1", 10);
    const pixelRepresentation = data.uint16("x00280103") ?? 0;
    const photometricInterpretation = (data.string("x00280004") ?? "").replace(/\0/g, "").trim();
    const bitsAllocated = data.uint16("x00280100") ?? 16;
    const bitsStored = data.uint16("x00280101") ?? bitsAllocated;
    if (data.elements.x00283000) {
      throw new Error("This DICOM uses a Modality LUT Sequence. Export it with linear Rescale Slope/Intercept tags to match the browser inference pipeline.");
    }
    if (!width || !height || width > 8192 || height > 8192 || width * height > 64_000_000 || samplesPerPixel !== 1 || frames !== 1 || ![8, 16].includes(bitsAllocated) || bitsStored < 1 || bitsStored > bitsAllocated || ![0, 1].includes(pixelRepresentation) || !["MONOCHROME1", "MONOCHROME2"].includes(photometricInterpretation)) {
      throw new Error("Use a single-frame, monochrome DICOM slice with valid 8- or 16-bit pixels under 64 megapixels.");
    }
    const pixelElement = data.elements.x7fe00010;
    if (!pixelElement) throw new Error("The DICOM file does not contain pixel data.");
    const littleEndian = transferSyntax !== "1.2.840.10008.1.2.2";
    const view = new DataView(buffer, pixelElement.dataOffset, pixelElement.length);
    const signed = pixelRepresentation === 1;
    const slope = Number.parseFloat(data.string("x00281053") ?? "1") || 1;
    const intercept = Number.parseFloat(data.string("x00281052") ?? "0") || 0;
    const padding = (signed ? data.int16("x00280120") : data.uint16("x00280120")) ?? Number.NaN;
    const paddingLimit = (signed ? data.int16("x00280121") : data.uint16("x00280121")) ?? Number.NaN;
    const invert = photometricInterpretation === "MONOCHROME1";
    const count = width * height;
    if (pixelElement.length < count * (bitsAllocated / 8)) throw new Error("The pixel data is incomplete or truncated.");
    const raw = new Float32Array(count);
    const paddingMask = new Uint8Array(count);
    let min = Infinity;
    let max = -Infinity;
    for (let i = 0; i < count; i++) {
      const value = bitsAllocated === 16
        ? signed ? view.getInt16(i * 2, littleEndian) : view.getUint16(i * 2, littleEndian)
        : signed ? view.getInt8(i) : view.getUint8(i);
      const storedValue = signed && bitsStored < bitsAllocated
        ? (value << (bitsAllocated - bitsStored)) >> (bitsAllocated - bitsStored)
        : !signed && bitsStored < bitsAllocated ? value & (2 ** bitsStored - 1) : value;
      const isPadding = Number.isFinite(padding) && (Number.isFinite(paddingLimit)
        ? storedValue >= Math.min(padding, paddingLimit) && storedValue <= Math.max(padding, paddingLimit)
        : storedValue === padding);
      paddingMask[i] = isPadding ? 1 : 0;
      const hu = isPadding ? -1000 : storedValue * slope + intercept;
      raw[i] = hu;
      if (!isPadding) {
        min = Math.min(min, hu);
        max = Math.max(max, hu);
      }
    }
    if (invert && Number.isFinite(min) && Number.isFinite(max)) {
      for (let i = 0; i < raw.length; i++) {
        if (!paddingMask[i]) raw[i] = max + min - raw[i];
      }
    }
    return { hu: raw, width, height };
  });
}

function resizeChannel(source: Float32Array, sourceWidth: number, sourceHeight: number, size: number) {
  const output = new Float32Array(size * size);
  const scaleX = sourceWidth / size;
  const scaleY = sourceHeight / size;
  if (sourceWidth > size || sourceHeight > size) {
    for (let y = 0; y < size; y++) {
      const top = y * scaleY;
      const bottom = (y + 1) * scaleY;
      for (let x = 0; x < size; x++) {
        const left = x * scaleX;
        const right = (x + 1) * scaleX;
        let sum = 0;
        let weight = 0;
        for (let sourceY = Math.floor(top); sourceY < Math.min(sourceHeight, Math.ceil(bottom)); sourceY++) {
          const weightY = Math.max(0, Math.min(bottom, sourceY + 1) - Math.max(top, sourceY));
          for (let sourceX = Math.floor(left); sourceX < Math.min(sourceWidth, Math.ceil(right)); sourceX++) {
            const weightX = Math.max(0, Math.min(right, sourceX + 1) - Math.max(left, sourceX));
            const cellWeight = weightX * weightY;
            sum += source[sourceY * sourceWidth + sourceX] * cellWeight;
            weight += cellWeight;
          }
        }
        output[y * size + x] = sum / weight;
      }
    }
    return output;
  }
  for (let y = 0; y < size; y++) {
    const sy = (y + 0.5) * scaleY - 0.5;
    const y0 = Math.max(0, Math.floor(sy));
    const y1 = Math.min(sourceHeight - 1, y0 + 1);
    const fy = Math.max(0, sy - y0);
    for (let x = 0; x < size; x++) {
      const sx = (x + 0.5) * scaleX - 0.5;
      const x0 = Math.max(0, Math.floor(sx));
      const x1 = Math.min(sourceWidth - 1, x0 + 1);
      const fx = Math.max(0, sx - x0);
      const a = source[y0 * sourceWidth + x0] * (1 - fx) + source[y0 * sourceWidth + x1] * fx;
      const b = source[y1 * sourceWidth + x0] * (1 - fx) + source[y1 * sourceWidth + x1] * fx;
      output[y * size + x] = a * (1 - fy) + b * fy;
    }
  }
  return output;
}

function readOnnxMetadata(bytes: Uint8Array) {
  const metadata = new Map<string, string>();
  function readVarint(data: Uint8Array, cursor: { value: number }) {
    let result = 0;
    let shift = 0;
    while (cursor.value < data.length) {
      const byte = data[cursor.value++];
      result += (byte & 0x7f) * 2 ** shift;
      if ((byte & 0x80) === 0) return result;
      shift += 7;
      if (shift > 49) throw new Error("Invalid ONNX metadata encoding.");
    }
    throw new Error("Invalid ONNX metadata encoding.");
  }
  function readLength(data: Uint8Array, cursor: { value: number }) {
    const length = readVarint(data, cursor);
    const end = cursor.value + length;
    if (end > data.length) throw new Error("Invalid ONNX metadata encoding.");
    const value = data.subarray(cursor.value, end);
    cursor.value = end;
    return value;
  }
  function readEntry(entry: Uint8Array) {
    const result = { key: "", value: "" };
    const cursor = { value: 0 };
    while (cursor.value < entry.length) {
      const tag = readVarint(entry, cursor);
      const field = tag >>> 3;
      const wire = tag & 7;
      if (wire === 2) {
        const value = new TextDecoder().decode(readLength(entry, cursor));
        if (field === 1) result.key = value;
        if (field === 2) result.value = value;
      } else if (wire === 0) readVarint(entry, cursor);
      else if (wire === 1) cursor.value += 8;
      else if (wire === 5) cursor.value += 4;
      else throw new Error("Invalid ONNX metadata encoding.");
    }
    return result;
  }
  const cursor = { value: 0 };
  while (cursor.value < bytes.length) {
    const tag = readVarint(bytes, cursor);
    const field = tag >>> 3;
    const wire = tag & 7;
    if (field === 14 && wire === 2) {
      const entry = readEntry(readLength(bytes, cursor));
      if (entry.key) metadata.set(entry.key, entry.value);
    } else if (wire === 2) readLength(bytes, cursor);
    else if (wire === 0) readVarint(bytes, cursor);
    else if (wire === 1) cursor.value += 8;
    else if (wire === 5) cursor.value += 4;
    else throw new Error("Invalid ONNX model encoding.");
  }
  return metadata;
}

const modelSessions = new WeakMap<File, Promise<ort.InferenceSession>>();

export function preloadModel(modelFile: File) {
  if (modelFile.size > 250 * 1024 * 1024) throw new Error("Model file is too large for an in-browser test (maximum 250 MB).");
  let sessionPromise = modelSessions.get(modelFile);
  if (!sessionPromise) {
    sessionPromise = modelFile.arrayBuffer().then((buffer) =>
      ort.InferenceSession.create(new Uint8Array(buffer), { executionProviders: ["wasm"] }),
    );
    modelSessions.set(modelFile, sessionPromise);
    sessionPromise.catch(() => modelSessions.delete(modelFile));
  }
  return sessionPromise;
}

export async function runInference(modelFile: File, dicomFile: File, normalize: boolean) {
  if (modelFile.size > 250 * 1024 * 1024) throw new Error("Model file is too large for an in-browser test (maximum 250 MB).");
  if (dicomFile.size > 128 * 1024 * 1024) throw new Error("DICOM file is too large for an in-browser test (maximum 128 MB).");
  const [modelBuffer, session] = await Promise.all([modelFile.arrayBuffer(), preloadModel(modelFile)]);
  const metadata = readOnnxMetadata(new Uint8Array(modelBuffer));
  if (session.inputNames.length !== 1 || session.outputNames.length !== 1) {
    throw new Error("Expected one model input and one probability output, matching the notebook ONNX export.");
  }
    const inputName = session.inputNames[0];
    const outputName = session.outputNames[0];
    const inputMetadata = session.inputMetadata[0] as { shape?: Array<number | string> } | undefined;
    const shape = inputMetadata?.shape ?? [];
    const imageSize = typeof shape[2] === "number" ? shape[2] : Number.parseInt(metadata.get("image_size") ?? "256", 10);
    if (shape.length !== 4 || (typeof shape[1] === "number" && shape[1] !== 3)) {
      throw new Error("Model input must have shape [batch, 3, height, width], as exported by the notebook.");
    }
    if (!Number.isInteger(imageSize) || imageSize < 32 || imageSize > 1024) {
      throw new Error("The model has an unsupported image size. Use a checkpoint exported at 32–1024 px.");
    }
    const slice = await readSlice(dicomFile);
    const windowsMetadata = metadata.get("ct_windows");
    const windowsConfig = windowsMetadata ? JSON.parse(windowsMetadata) as Record<string, [number, number]> : null;
    const windows = windowsConfig
      ? [windowsConfig.brain, windowsConfig.subdural, windowsConfig.bone]
      : [[40, 80], [80, 200], [600, 2800]] as const;
    if (windows.some((window) => !window || window.length !== 2 || !window.every(Number.isFinite) || window[1] <= 0)) {
      throw new Error("The model contains invalid CT window metadata.");
    }
    const mean = metadata.has("imagenet_mean") ? JSON.parse(metadata.get("imagenet_mean")!) as number[] : [0.485, 0.456, 0.406];
    const std = metadata.has("imagenet_std") ? JSON.parse(metadata.get("imagenet_std")!) as number[] : [0.229, 0.224, 0.225];
    if (mean.length !== 3 || std.length !== 3 || !mean.every(Number.isFinite) || !std.every((value) => Number.isFinite(value) && value !== 0)) {
      throw new Error("The model contains invalid normalization metadata.");
    }
    const labelMetadata = metadata.get("label_cols");
    const labelColumns = labelMetadata ? JSON.parse(labelMetadata) as string[] : LABELS.map((item) => item.key);
    if (labelColumns.length !== 6 || !LABELS.every((item) => labelColumns.includes(item.key))) {
      throw new Error("Model label metadata does not match the notebook's six hemorrhage classes.");
    }
    const input = new Float32Array(3 * imageSize * imageSize);
    const preview = new Uint8Array(slice.width * slice.height);
    for (let i = 0; i < slice.hu.length; i++) {
      preview[i] = Math.round(Math.max(0, Math.min(1, (slice.hu[i] - 0) / 80)) * 255);
    }
    for (let channel = 0; channel < 3; channel++) {
      const [level, width] = windows[channel];
      const low = level - width / 2;
      const source = Float32Array.from(slice.hu, (hu) => Math.max(0, Math.min(1, (hu - low) / width)));
      const resized = resizeChannel(source, slice.width, slice.height, imageSize);
      const offset = channel * imageSize * imageSize;
      for (let i = 0; i < resized.length; i++) {
        input[offset + i] = normalize ? (resized[i] - mean[channel]) / std[channel] : resized[i];
      }
    }
    const tensor = new ort.Tensor("float32", input, [1, 3, imageSize, imageSize]);
    const output = await session.run({ [inputName]: tensor });
    const values = output[outputName]?.data;
    if (!values || values.length !== 6) throw new Error("Model output must contain exactly six hemorrhage probabilities.");
    const probabilities = Array.from(values, Number);
    if (probabilities.some((value) => !Number.isFinite(value) || value < 0 || value > 1)) {
      throw new Error("Model output must contain six finite sigmoid probabilities between 0 and 1.");
    }
    const predictions: Prediction[] = LABELS.map((item) => {
      const index = labelColumns.indexOf(item.key);
      return { key: item.key, label: item.label, probability: probabilities[index] };
    });
    const previewImage = { pixels: Array.from(preview), width: slice.width, height: slice.height };
    return { predictions, preview: previewImage, imageSize, inferenceTarget: "WebAssembly · local", windows, metadataDetected: metadata.size > 0, normalizationApplied: normalize };
}
