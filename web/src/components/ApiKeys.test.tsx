import { isValidElement, type ReactElement, type ReactNode } from "react"
import { renderToStaticMarkup } from "react-dom/server"
import { describe, expect, it, vi } from "vitest"

import { ApiKeysView } from "./ApiKeys"
import { NO_KEYS, type KeyListing } from "@/lib/keys"
import de from "@/i18n/de"
import en from "@/i18n/en"
import id from "@/i18n/id"
import it_ from "@/i18n/it"
import zhCN from "@/i18n/zh-CN"
import zhTW from "@/i18n/zh-TW"

/* The real English strings, so what is asserted is what a person reads. */
vi.mock("@/i18n", async () => {
  const dict = (await import("@/i18n/en")).default as Record<string, string>
  return {
    useLocale: () => ({
      t: (key: string, vars?: Record<string, string | number>) =>
        (dict[key] ?? key).replace(/\{\{(\w+)\}\}/g, (_, name: string) => String(vars?.[name] ?? `{{${name}}}`)),
    }),
  }
})

const listing = (extra: Partial<KeyListing> = {}): KeyListing => ({
  available: true, groups: ["web", "files", "git"], problem: null,
  keys: [{ name: "laptop", tools: ["web", "git"], created: 0 }, { name: "phone", tools: [], created: 0 }], ...extra,
})

function props(over: Partial<Parameters<typeof ApiKeysView>[0]> = {}) {
  return {
    listing: listing(), busy: false, error: "", name: "", ticked: [] as string[], made: null, copied: false, confirming: null as string | null,
    onName: vi.fn(), onTick: vi.fn(), onMake: vi.fn(), onAskRemove: vi.fn(), onRemove: vi.fn(), onCopy: vi.fn(), onDone: vi.fn(), ...over,
  }
}
const html = (over: Parameters<typeof props>[0] = {}) => renderToStaticMarkup(<ApiKeysView {...props(over)} />)

type Found = ReactElement<Record<string, any>> // eslint-disable-line @typescript-eslint/no-explicit-any
function findAll(node: ReactNode, match: (element: Found) => boolean, found: Found[] = []): Found[] {
  if (Array.isArray(node)) { node.forEach((child) => findAll(child, match, found)); return found }
  if (!isValidElement(node)) return found
  const element = node as Found
  if (match(element)) found.push(element)
  findAll(element.props.children as ReactNode, match, found)
  return found
}
const byLabel = (tree: ReactNode, label: string) => {
  const hits = findAll(tree, (element) => element.props["aria-label"] === label)
  expect(hits, `a control labelled "${label}"`).toHaveLength(1)
  return hits[0].props
}
const submit = (tree: ReactNode) => {
  const hits = findAll(tree, (element) => element.props.type === "submit")
  expect(hits).toHaveLength(1)
  return hits[0].props
}
const view = (over: Parameters<typeof props>[0] = {}) => {
  const p = props(over)
  return { p, tree: ApiKeysView(p) as ReactNode }
}

describe("the keys section", () => {
  it("is not drawn for a router without keys, or for a page that holds a key of its own", () => {
    expect(html({ listing: NO_KEYS })).toBe("")
  })

  it("lists each key with what it may use, and says models only for one with no tools", () => {
    const out = html()
    expect(out).toContain("laptop")
    expect(out).toContain("web, git")
    expect(out).toContain("phone")
    expect(out).toContain("models only")
    expect(out).toContain("never given the tools that change files")
  })

  it("says so when there are none, and still offers the form", () => {
    const out = html({ listing: listing({ keys: [] }) })
    expect(out).toContain("No keys of their own yet.")
    expect(out).toContain("Key name")
    expect(out).toContain("Make key")
  })

  it("offers the groups the router named, never write", () => {
    const out = html()
    for (const label of ["Web", "Files", "Git"]) expect(out).toContain(label)
    expect(out).not.toMatch(/>\s*Write\s*</)
  })

  it("locks every control when the key file is not valid, and says why", () => {
    const out = html({ listing: listing({ problem: "the key file is not valid JSON" }), name: "x" })
    expect(out).toContain("the key file is not valid JSON")
    const { tree } = view({ listing: listing({ problem: "the key file is not valid JSON" }), name: "x" })
    expect(submit(tree).disabled).toBe(true)
    expect(byLabel(tree, "Key name").disabled).toBe(true)
    expect(byLabel(tree, "Remove the key laptop").disabled).toBe(true)
  })

  it("keeps the make button off until there is a name, and while a change is on its way", () => {
    expect(submit(view({ name: "" }).tree).disabled).toBe(true)
    expect(submit(view({ name: "  " }).tree).disabled).toBe(true)
    expect(submit(view({ name: "x" }).tree).disabled).toBe(false)
    expect(submit(view({ name: "x", busy: true }).tree).disabled).toBe(true)
    expect(html({ name: "x", busy: true })).toContain("Saving…")
  })

  it("shows the key that was just made once, with copy and done, and says it is not kept", () => {
    const out = html({ made: { name: "laptop", tools: ["web"], key: "coli-SECRET" } })
    expect(out).toContain("coli-SECRET")
    expect(out).toContain("copy it now")
    expect(out).toContain("keeps only a hash")
    expect(out).toContain("Copy")
    expect(html()).not.toContain("coli-")
    expect(html({ made: { name: "laptop", tools: [], key: "coli-X" }, copied: true })).toContain("Copied")
  })

  it("asks before it removes, and removes only on the yes", () => {
    const { p, tree } = view()
    byLabel(tree, "Remove the key laptop").onClick()
    expect(p.onAskRemove).toHaveBeenCalledWith("laptop")
    expect(p.onRemove).not.toHaveBeenCalled()
    const asking = view({ confirming: "laptop" })
    expect(renderToStaticMarkup(<ApiKeysView {...asking.p} />)).toContain("Remove laptop? Whatever uses it stops working.")
    byLabel(asking.tree, "Yes, remove the key laptop").onClick()
    expect(asking.p.onRemove).toHaveBeenCalledWith("laptop")
    expect(findAll(asking.tree, (e) => e.props["aria-label"] === "Remove the key phone")).toHaveLength(1)    // the others still show Remove
  })

  it("passes the name, the ticks and the submit to its handlers", () => {
    const { p, tree } = view({ name: "ci" })
    const form = findAll(tree, (e) => e.type === "form")[0]
    const prevent = vi.fn()
    form.props.onSubmit({ preventDefault: prevent })
    expect(prevent).toHaveBeenCalled()
    expect(p.onMake).toHaveBeenCalled()
    byLabel(tree, "Key name").onChange({ target: { value: "ci2" } })
    expect(p.onName).toHaveBeenCalledWith("ci2")
    const boxes = findAll(tree, (e) => e.type === "input" && e.props.type === "checkbox")
    expect(boxes).toHaveLength(3)
    boxes[1].props.onChange({ target: { checked: true } })
    expect(p.onTick).toHaveBeenCalledWith("files", true)
  })

  it("shows the router's refusal", () => {
    expect(html({ error: "a key called laptop exists already (remove it first)" })).toContain("exists already")
  })
})

describe("the words", () => {
  const KEYS = Object.keys(en).filter((key) => key.startsWith("keys."))
  const placeholders = (text: string) => (text.match(/\{\{\w+\}\}/g) ?? []).sort().join(",")

  it("are in every language, with the same placeholders", () => {
    expect(KEYS.length).toBeGreaterThan(25)
    for (const [code, dict] of Object.entries({ de, id, it: it_, "zh-CN": zhCN, "zh-TW": zhTW }) as Array<[string, Record<string, string>]>) {
      for (const key of KEYS) {
        expect(dict[key], `${code} ${key}`).toBeTruthy()
        expect(placeholders(dict[key]), `${code} ${key}`).toBe(placeholders((en as Record<string, string>)[key]))
      }
      expect(Object.keys(dict).filter((key) => key.startsWith("keys.") && !(key in en)), code).toEqual([])
    }
  })
})
