export function encodeVector(values: ArrayLike<number>): string {
  const view = new DataView(new ArrayBuffer(values.length * 4));
  for (let i = 0; i < values.length; i++) view.setFloat32(4 * i, Number(values[i]), true);
  const bytes = new Uint8Array(view.buffer);
  let binary = "";
  // Bound the argument count even for large embeddings.
  for (let i = 0; i < bytes.length; i += 8192) {
    binary += String.fromCharCode(...bytes.subarray(i, i + 8192));
  }
  return btoa(binary);
}

function halfFloat(bits: number): number {
  const sign = bits & 0x8000 ? -1 : 1;
  const exponent = (bits >> 10) & 31;
  const fraction = bits & 1023;
  if (exponent === 31) return fraction ? NaN : sign * Infinity;
  if (exponent === 0) return sign * fraction * 2 ** -24;
  return sign * (1 + fraction / 1024) * 2 ** (exponent - 15);
}

export function decodeVector(encoded: string, dtype: "f32" | "f16" | "i8" = "f32"): Float32Array {
  const width = { f32: 4, f16: 2, i8: 1 }[dtype];
  if (!width) throw new Error("unsupported vector dtype");
  const binary = atob(encoded);
  if (binary.length % width) throw new Error("invalid vector byte length");
  const view = new DataView(Uint8Array.from(binary, c => c.charCodeAt(0)).buffer);
  const result = new Float32Array(binary.length / width);
  for (let i = 0; i < result.length; i++) {
    result[i] = dtype === "f32" ? view.getFloat32(i * 4, true)
      : dtype === "f16" ? halfFloat(view.getUint16(i * 2, true)) : view.getInt8(i);
  }
  return result;
}

type Fields = Record<string, unknown>;

function isFields(value: unknown): value is Fields {
  return typeof value === "object" && value !== null && !Array.isArray(value) && !ArrayBuffer.isView(value);
}

function mapChanged(values: unknown, transform: (value: unknown) => unknown): unknown {
  if (!Array.isArray(values)) return values;
  let result = values;
  values.forEach((value, i) => {
    const updated = transform(value);
    if (!Object.is(value, updated)) {
      if (result === values) result = values.slice();
      result[i] = updated;
    }
  });
  return result;
}

function vectorValue(value: unknown, encode: boolean): unknown {
  if (ArrayBuffer.isView(value) && "length" in value) {
    const numbers = value as unknown as ArrayLike<number>;
    return encode && numbers.length ? encodeVector(numbers) : Array.from(numbers, Number);
  }
  if (!Array.isArray(value) || !value.length) return value;
  if (encode && value.every(n => typeof n === "number")) return encodeVector(value);
  // Nested typed vectors must remain JSON arrays, including in patches.
  return mapChanged(value, item => vectorValue(item, false));
}

export function prepareWrite(body: Fields): Fields {
  const names = new Set(["vector"]);
  if (isFields(body.schema)) {
    for (const [name, field] of Object.entries(body.schema)) {
      const type = isFields(field) ? field.type : field;
      if (typeof type === "string" && type.endsWith("[]")) names.delete(name);
      else if (isFields(field) && (field.ann === true || isFields(field.ann))) names.add(name);
    }
  }

  let result = body;
  for (const key of ["upsert_rows", "upsert_columns", "patch_rows", "patch_columns"]) {
    const columns = key.endsWith("_columns");
    function fields(row: unknown): unknown {
      if (!isFields(row)) return row;
      let copy = row;
      for (const [name, value] of Object.entries(row)) {
        const encode = key.startsWith("upsert") && names.has(name);
        const updated = columns && Array.isArray(value)
          ? mapChanged(value, item => vectorValue(item, encode))
          : vectorValue(value, !columns && encode);
        if (!Object.is(updated, value)) {
          if (copy === row) copy = { ...row };
          copy[name] = updated;
        }
      }
      return copy;
    }
    const updated = columns ? fields(body[key]) : mapChanged(body[key], fields);
    if (updated !== body[key]) {
      if (result === body) result = { ...body };
      result[key] = updated;
    }
  }
  return result;
}
