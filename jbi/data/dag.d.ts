// GENERATED from dag.schema.json by `python3 -m jbi.dag_types`. Do not edit by hand.
// A list section that holds nothing holds exactly one None entry: [{ none: "<reason>" }].

export type Text = string;

export type Id = string;

export type Relpath = string;

export interface None {
  none: string;
}

export interface Feature {
  id: Id;
  title: Text;
  tasks: Array<Id>;
  e2e_acceptance: Text;
  test_surface: Text;
}

export interface Node {
  id: Id;
  title: Text;
  spec: Relpath;
  plan: Relpath;
  user_summary: string;
  screens: Array<Screen> | NoneList;
  architecture: {
    components: Array<Text>;
    decisions: Array<Decision> | NoneList;
  };
  architecture_delta: ArchitectureDelta;
  contracts: Array<Contract>;
  behaviours: Array<Behaviour>;
  feature_flag: {
    name: Text;
    default: false;
  } | None;
  tasks: Array<Task>;
}

export type NoneList = Array<None>;

export interface Screen {
  id: Id;
  route: Text;
  state: Text;
  evidence_path?: Text;
}

export interface Decision {
  id: Id;
  reason: Text;
  decision: Text;
  files: Array<Relpath>;
}

export interface ArchitectureDelta {
  resources: Array<Resource> | NoneList;
  requests: Array<Request> | NoneList;
  abstractions: Array<Abstraction> | NoneList;
}

export type Change = "existing" | "added" | "changed" | "removed";

export interface Resource {
  id: Id;
  kind: "service" | "pod" | "store" | "queue" | "cache" | "endpoint" | "page" | "external";
  label: Text;
  change: Change;
  contract?: Text;
}

export interface Request {
  from: Id;
  to: Id;
  label: Text;
  input_shape?: Text;
  output_shape?: Text;
  change: Change;
  contract?: Text;
}

export interface Abstraction {
  id: Id;
  name: Text;
  kind: "module" | "service" | "class" | "interface" | "type" | "function" | "component";
  parent: string | null;
  change: Change;
  reason: Text;
  shape?: Text;
  file?: Relpath;
}

export interface Contract {
  id: string;
  kind: "type" | "function" | "route" | "collection" | "index" | "event" | "config";
  signature: Text;
  file: Relpath;
  symbol: Text;
  consequences?: {
    callers: Array<Relpath>;
    registries: Array<Relpath>;
    census_pins: Array<Relpath>;
    generated: Array<Relpath>;
    digest: string;
  };
  frozen?: {
    date: string;
    by: Text;
  };
}

export interface Behaviour {
  id: string;
  case_id: string;
  ears: string;
  user_visible: boolean;
  before?: Text;
  after?: Text;
  screen?: Id;
  contracts: Array<string>;
  tests: Array<Descriptor>;
}

export interface Descriptor {
  id: Text;
  case_id: string;
  file: Relpath;
  title: Text;
  runner: "jest" | "vitest" | "playwright" | "node-test" | "pytest" | "unittest";
  config?: Relpath;
  given: Text;
  when: Text;
  then: Text;
  assert: Array<{
    target: Text;
    op: Text;
    value?: unknown;
  }>;
  base_failure: {
    kind: "assertion" | "not_implemented";
    match: Text;
  };
  mutants: Array<{
    file: Relpath;
    symbol: Text;
    op: "return-early" | "negate-condition" | "drop-call" | "constant";
  }> | NoneList;
  fixtures: Array<"mongo" | "redis" | "clamd" | "minio" | "backend" | "ui" | "browser"> | NoneList;
  surface?: string | null;
}

export interface Owned {
  path: Relpath;
  kind: "edit" | "create" | "append" | "generated";
  source: "closure" | "hand";
  reason?: Text;
  distinct_from?: Relpath;
}

export interface Task {
  id: Id;
  title: Text;
  goal: string;
  deps: Array<Id>;
  behaviours: Array<string>;
  owns: Array<Owned>;
  reads?: Array<Relpath>;
  read_only?: Array<Relpath>;
  services: Array<Text> | NoneList;
  acceptance: Text;
  invariants: Array<{
    text: Text;
    proven_by: Array<Text>;
  }> | NoneList;
  steps?: Relpath;
  complexity: "S" | "M" | "L";
  effort: "XS" | "S" | "M" | "L" | "XL";
  eta_s?: number;
  tier2?: boolean;
  notes?: Text;
  needs_env?: Array<Text>;
  ci_machinery?: boolean;
  size_reason?: Text;
  allow_conflict_reason?: Text;
  split_plan?: Text;
}

export interface Dag {
  schemaVersion: 2;
  project: Text;
  repo: Text;
  mode: "new" | "existing";
  base: string;
  branch?: Text;
  index_digest?: string;
  writer: Array<{
    stage: "architect" | "contracts" | "behaviours" | "splitter" | "assess" | "revise";
    model: Text;
    brief?: Text;
    receipt: Text;
  }>;
  completed_deps: Array<Id>;
  external_completed_deps?: Array<Id>;
  pending_deps?: Array<Id>;
  features?: Array<Feature>;
  nodes: Array<Node>;
}
