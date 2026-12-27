export interface Options {
  /** OCR engine for scanned pages. "tesseract" must be installed on the machine; "paddleocr" is downloaded by uv. */
  ocr?: "paddleocr" | "tesseract";
  /** OCR languages, for example ["hi", "en"]. */
  languages?: string | string[];
  /** A Python that has docstruct-rag installed, instead of uv. Also: the variable DOCSTRUCT_PYTHON. */
  python?: string;
  signal?: AbortSignal;
}

export interface Chunk {
  chunk_id: string;
  chunk_type: string;
  content: string;
  section_path: Record<string, string | null>;
  /** First page, counted from 0. */
  page_num: number;
  /** Last page, counted from 0. */
  page_end: number;
  reading_order: number;
  source_block_ids: string[];
  metadata: Record<string, unknown>;
}

export interface Result {
  path: string;
  diagnostics: { pages: number; n_blocks: number; n_chunks: number; likely_scanned: boolean } & Record<string, unknown>;
  chunks: Chunk[];
}

/** A chunk with its places on the pages. Pages count from 1. */
export interface ChunkRecord {
  id: string;
  text: string;
  type: string;
  section: string[];
  page_start: number;
  page_end: number;
  metadata: Record<string, unknown>;
  source_regions: { page: number; bbox: [number, number, number, number] | null; type: string }[];
}

/** The elements of the document and how they belong together. Pages count from 1. */
export interface Structure {
  source: string;
  pages: ({ page: number; elements: string[] } & Record<string, unknown>)[];
  elements: ({ id: string; type: string; page: number } & Record<string, unknown>)[];
  relations: ({ type: string; from: string; to: string } & Record<string, unknown>)[];
}

/** Read a PDF from a path, a file URL or its bytes. */
export function parse(pdf: string | URL | Uint8Array, options?: Options & { format?: "json" }): Promise<Result>;
export function parse(pdf: string | URL | Uint8Array, options: Options & { format: "records" }): Promise<ChunkRecord[]>;
export function parse(pdf: string | URL | Uint8Array, options: Options & { format: "structure" }): Promise<Structure>;
export function parse(pdf: string | URL | Uint8Array, options: Options & { format: "md" | "text" }): Promise<string>;

export function command(options?: Pick<Options, "python" | "ocr">): [program: string, args: string[]];
