export type StylePreset = "light" | "dark";
export type BeatType =
  | "hook"
  | "architecture"
  | "equation"
  | "benchmark"
  | "ablation"
  | "verdict";
export type VisualKind =
  | "auto"
  | "concept_split"
  | "dataflow_packets"
  | "equation_walkthrough"
  | "matrix_grid"
  | "scaling_curve"
  | "benchmark_bars"
  | "key_takeaways";
export type GenerationMode = "ai" | "heuristic" | "demo";

export type AnalysisModuleId =
  | "executive_summary"
  | "topics_and_math"
  | "benchmarks_and_ablations"
  | "bottlenecks_and_critique";

export interface ProviderPreset {
  id: string;
  label: string;
  base_url: string;
  default_model: string;
  is_local: boolean;
  default_ctx: number;
  suggestions: string[];
}

export interface LLMConfigPayload {
  provider_mode: string;
  base_url: string;
  model_name: string;
  api_key: string;
  temperature: number;
  num_ctx: number;
  max_output_tokens: number;
  execution_strategy: string;
  strip_references: boolean;
}

export interface PaperSummary {
  paper_id: string;
  title: string;
  arxiv_id: string | null;
  source_type: string;
  page_count: number;
  tokens_cleaned: number;
  created_at: string;
}

export interface ExtractedSection {
  name: string;
  content: string;
  tokens: number;
}

export interface ExtractedTable {
  table_id: string;
  page_number: number;
  caption: string;
  markdown: string;
  row_count: number;
  col_count: number;
}

export interface ExtractedEquation {
  eq_id: string;
  label: string;
  latex: string;
  page_number: number;
  section: string;
}

export interface ExtractedFigure {
  figure_id: string;
  page_number: number;
  caption: string;
  width: number;
  height: number;
  image_b64: string;
}

export interface BenchmarkChart {
  table_id: string;
  page_number: number;
  caption: string;
  label_column: string;
  metric_columns: string[];
  rows: Array<Record<string, string | number>>;
}

/** missing: the paper has no such section or table. check: not found, may still be right. */
export type CheckStatus = "found" | "missing" | "check";

export interface VerificationItem {
  citation: string;
  kind: "section" | "equation" | "table" | "figure" | "number";
  status: CheckStatus;
  reason: string;
  group: string;
  /** For numbers: the sentence or table row it was checked in. */
  claim?: string;
}

export interface VerificationReport {
  verdict: "nothing_to_check" | "missing_references" | "needs_review" | "all_found";
  references_total: number;
  references_found: number;
  references_missing: number;
  numbers_total: number;
  numbers_found: number;
  missing_data_disclosures: number;
  items: VerificationItem[];
  /** Numbers in sentences without a citation. Missing in reports saved by older versions. */
  unsourced?: Array<Pick<VerificationItem, "citation" | "claim">>;
}

export interface ModuleAnalysisRecord {
  content: string;
  telemetry?: Record<string, unknown>;
  reasoning?: string;
  verification?: VerificationReport;
  updated_at?: string;
}

export interface ChatSource {
  chunk_id: string;
  section: string;
  kind: string;
  page_number: number;
}

export interface ChatMessage {
  role: "user" | "assistant";
  content: string;
  sources?: ChatSource[];
  reasoning?: string;
  verification?: VerificationReport;
}

export interface FlowNode {
  id: string;
  label: string;
  sublabel: string;
}

export interface FlowEdge {
  src: string;
  dst: string;
  label: string;
}

export interface ChartDatum {
  label: string;
  value: number;
  unit: string;
  highlight: boolean;
}

export interface VisualBeat {
  narration: string;
  visual_cue?: string;
  focus?: string;
}

export interface SplitSide {
  heading: string;
  badge?: string;
  items: string[];
}

export interface ConceptSplitSpec {
  left: SplitSide;
  right: SplitSide;
  transform_label?: string;
}

export interface MatrixGridSpec {
  title?: string;
  rows: number;
  cols: number;
  row_label?: string;
  col_label?: string;
  mode: "quantize" | "attention" | "prune" | "tile";
  before_caption?: string;
  after_caption?: string;
}

export interface EquationStep {
  symbol: string;
  meaning: string;
}

export interface CurveSeries {
  label: string;
  kind: "quadratic" | "linear" | "log" | "sqrt" | "sublinear";
  highlight?: boolean;
}

export interface ScalingCurveSpec {
  title?: string;
  x_label?: string;
  y_label?: string;
  series: CurveSeries[];
}

export interface SceneVisualSpec {
  visual_kind?: VisualKind;
  bullet_points: string[];
  equations: string[];
  equation_steps?: EquationStep[];
  flow_nodes: FlowNode[];
  flow_edges: FlowEdge[];
  concept_split?: ConceptSplitSpec | null;
  matrix_grid?: MatrixGridSpec | null;
  scaling_curve?: ScalingCurveSpec | null;
  chart_title: string;
  chart_items: ChartDatum[];
  callout: string;
}

export interface StoryboardScene {
  scene_id: string;
  beat_type: BeatType;
  title: string;
  subtitle: string;
  narration: string;
  beats?: VisualBeat[];
  duration_sec: number;
  citations: string[];
  visual: SceneVisualSpec;
}

export interface VideoStoryboard {
  paper_title: string;
  arxiv_id: string | null;
  style_preset: StylePreset;
  target_duration_sec: number;
  generation_mode?: GenerationMode;
  scenes: StoryboardScene[];
}

export interface RenderConfigPayload {
  quality: "low" | "medium" | "high";
  tts_mode: "edge" | "openai" | "silent";
  tts_voice: string;
  max_retries: number;
  enable_vision_qa: boolean;
  burn_subtitles: boolean;
  use_llm_coder: boolean;
  tts_base_url: string;
  tts_api_key: string;
  tts_model: string;
}

export interface RenderEvent {
  step: string;
  status: "info" | "success" | "warning" | "error";
  message: string;
  scene_id?: string | null;
  progress: number;
  code?: string | null;
}

export interface PaperDetail {
  paper_id: string;
  title: string;
  authors_or_header: string;
  arxiv_id: string | null;
  source_type: string;
  has_pdf: boolean;
  page_count: number;
  total_tokens_raw: number;
  total_tokens_cleaned: number;
  reference_tokens_saved: number;
  sections: ExtractedSection[];
  tables: ExtractedTable[];
  equations: ExtractedEquation[];
  figures: ExtractedFigure[];
  benchmarks: BenchmarkChart[];
  analyses: Record<string, ModuleAnalysisRecord>;
  chat_messages: ChatMessage[];
  storyboard: VideoStoryboard | null;
}

export interface HighlightTarget {
  kind: "pdf" | "section" | "equation" | "table" | "figure";
  ref: string;
  page?: number;
}

export interface TaskSettings {
  analysis: LLMConfigPayload;
  useSeparateVideoModel: boolean;
  videoCoder: LLMConfigPayload;
  useVisionQaModel: boolean;
  visionQa: LLMConfigPayload;
  ttsMode: "edge" | "openai" | "silent";
  ttsVoice: string;
  ttsBaseUrl: string;
  ttsApiKey: string;
  ttsModel: string;
}
