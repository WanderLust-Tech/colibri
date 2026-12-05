/* API keys of their own (docs/builtin-tools.md, "Keys of their own"): each may run models and use only the built-in tool groups it was given,
   and nothing that manages the router, and never the write tools. They are made, listed and removed with the router's own key (GET and POST
   /v1/keys, POST /v1/keys/delete). A key is shown once, when it is made: the router keeps only its hash.

   Plain data in, plain data out, so it is tested without React. */

export interface ApiKeyInfo {
  name: string
  /* Group names (web, files, git) and read-only tool names. Empty: it only runs models. */
  tools: string[]
  /* Seconds since 1970; 0 when the router did not say. */
  created: number
}

/* GET /v1/keys. `available` is false where there is nothing to ask: a router older than the feature, a plain `coli serve`, or a page that holds
   a key of its own (a key of its own may not manage keys: 403). */
export interface KeyListing {
  available: boolean
  keys: ApiKeyInfo[]
  /* The groups a key can be given. */
  groups: string[]
  problem: string | null
}

/* A key that was made: the key itself, which the router shows this once. */
export interface MadeKey { name: string; tools: string[]; key: string }

export const NO_KEYS: KeyListing = { available: false, keys: [], groups: [], problem: null }

/* What a key can be given when the router does not say. `write` is never among them: it asks a person first, and a key that could say yes itself
   would skip the person. */
export const DEFAULT_GROUPS = ["web", "files", "git"]

/* The name rule of api_keys.py, so the form says no before the router does. */
export const KEY_NAME = /^[A-Za-z0-9][A-Za-z0-9._-]{0,31}$/

const isObject = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null && !Array.isArray(value)

export function parseKeyListing(raw: unknown): KeyListing {
  if (!isObject(raw)) return NO_KEYS
  const keys = (Array.isArray(raw.data) ? raw.data : []).flatMap((item): ApiKeyInfo[] =>
    isObject(item) && typeof item.name === "string" && item.name
      ? [{
          name: item.name,
          tools: (Array.isArray(item.tools) ? item.tools : []).filter((tool): tool is string => typeof tool === "string"),
          created: typeof item.created === "number" && Number.isFinite(item.created) ? item.created : 0,
        }]
      : [])
  const groups = (Array.isArray(raw.groups) ? raw.groups : []).filter((group): group is string => typeof group === "string" && group !== "write")
  return { available: true, keys, groups: groups.length ? groups : DEFAULT_GROUPS, problem: typeof raw.problem === "string" && raw.problem ? raw.problem : null }
}

/* The name as the form may send it: trimmed, and only if the router would take it. */
export function keyNameError(name: string, existing: ApiKeyInfo[]): "empty" | "invalid" | "taken" | null {
  const trimmed = name.trim()
  if (!trimmed) return "empty"
  if (!KEY_NAME.test(trimmed)) return "invalid"
  if (existing.some((key) => key.name.toLowerCase() === trimmed.toLowerCase())) return "taken"
  return null
}

/* The tools ticked in the form, in the order the router lists the groups, without repeats and never `write`. */
export function chosenTools(ticked: Iterable<string>, groups: string[]): string[] {
  const set = new Set(ticked)
  return groups.filter((group) => group !== "write" && set.has(group))
}

/* What a key may use, in words for a list: the tools it was given, or that it only runs models. */
export function scopeText(tools: string[], none: string): string {
  return tools.length ? tools.join(", ") : none
}
