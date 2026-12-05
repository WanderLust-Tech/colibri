import { afterEach, describe, expect, it, vi } from "vitest"

import { createKey, deleteKey, listKeys } from "./api"
import { DEFAULT_GROUPS, KEY_NAME, NO_KEYS, chosenTools, keyNameError, parseKeyListing, scopeText } from "./keys"

const BASE = "http://localhost:8000/v1"
const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } })

afterEach(() => { vi.unstubAllGlobals() })

describe("the listing", () => {
  it("reads the keys, the groups and a problem with the file", () => {
    const listing = parseKeyListing({ data: [{ name: "laptop", tools: ["web", "git"], created: 1764900000 }, { name: "phone", tools: [], created: 0 }],
                                      groups: ["web", "files", "git"], problem: null })
    expect(listing.available).toBe(true)
    expect(listing.keys.map((k) => [k.name, k.tools, k.created])).toEqual([["laptop", ["web", "git"], 1764900000], ["phone", [], 0]])
    expect(listing.groups).toEqual(["web", "files", "git"])
    expect(parseKeyListing({ data: [], problem: "the key file is not valid JSON" }).problem).toBe("the key file is not valid JSON")
  })

  it("is not available for anything that is not a listing", () => {
    for (const raw of [null, undefined, "x", 3, []]) expect(parseKeyListing(raw)).toEqual(NO_KEYS)
  })

  it("drops entries without a name and tools that are not text", () => {
    const listing = parseKeyListing({ data: [{ tools: ["web"] }, { name: "" }, { name: "ok", tools: ["web", 3, null, "git"], created: "soon" }, 7] })
    expect(listing.keys).toEqual([{ name: "ok", tools: ["web", "git"], created: 0 }])
  })

  it("never offers write as a group, and falls back to the groups a key can be given", () => {
    expect(parseKeyListing({ data: [], groups: ["web", "write", "git"] }).groups).toEqual(["web", "git"])
    expect(parseKeyListing({ data: [] }).groups).toEqual(DEFAULT_GROUPS)
    expect(DEFAULT_GROUPS).not.toContain("write")
  })
})

describe("the form", () => {
  const existing = [{ name: "Laptop", tools: [], created: 0 }]
  it("checks the name as the router will", () => {
    expect(keyNameError("", existing)).toBe("empty")
    expect(keyNameError("   ", existing)).toBe("empty")
    for (const bad of ["a b", "-x", "x".repeat(33), "a/b", "ü"]) expect(keyNameError(bad, existing), bad).toBe("invalid")
    expect(keyNameError("laptop", existing)).toBe("taken")                 // the case does not make a second one
    expect(keyNameError(" phone ", existing)).toBeNull()
    expect(KEY_NAME.test("a.b_c-9")).toBe(true)
  })

  it("sends the ticked groups in the router's order, once, and never write", () => {
    expect(chosenTools(["git", "web", "git"], ["web", "files", "git"])).toEqual(["web", "git"])
    expect(chosenTools(["write", "web"], ["web", "write"])).toEqual(["web"])
    expect(chosenTools([], ["web", "files", "git"])).toEqual([])
  })

  it("says what a key may use, or that it only runs models", () => {
    expect(scopeText(["web", "git"], "models only")).toBe("web, git")
    expect(scopeText([], "models only")).toBe("models only")
  })
})

describe("the requests", () => {
  const stub = (response: Response) => {
    const fetchMock = vi.fn().mockResolvedValue(response)
    vi.stubGlobal("fetch", fetchMock)
    return fetchMock
  }

  it("lists with GET /v1/keys and the key", async () => {
    const fetchMock = stub(json({ data: [{ name: "laptop", tools: ["web"], created: 1 }], groups: ["web", "files", "git"] }))
    const listing = await listKeys(BASE, "secret")
    expect(fetchMock.mock.calls[0][0]).toBe("http://localhost:8000/v1/keys")
    expect(fetchMock.mock.calls[0][1].headers.Authorization).toBe("Bearer secret")
    expect(listing.keys[0].name).toBe("laptop")
  })

  it("is not an error for a router without keys (404) or a key that may not manage them (403)", async () => {
    for (const status of [404, 403]) {
      stub(json({ error: { message: "no" } }, status))
      expect(await listKeys(BASE, "k")).toEqual(NO_KEYS)
    }
    stub(json({ error: { message: "broken" } }, 500))
    await expect(listKeys(BASE, "k")).rejects.toThrow("broken")
  })

  it("makes a key with POST /v1/keys and hands back the key", async () => {
    const fetchMock = stub(json({ status: "created", key: "coli-ABC", name: "laptop", tools: ["web"] }))
    const made = await createKey(BASE, "secret", "laptop", ["web"])
    const [url, init] = fetchMock.mock.calls[0]
    expect([url, init.method, JSON.parse(init.body)]).toEqual(["http://localhost:8000/v1/keys", "POST", { name: "laptop", tools: ["web"] }])
    expect(made).toEqual({ name: "laptop", tools: ["web"], key: "coli-ABC" })
  })

  it("throws the router's own message when it refuses, and when it sends no key", async () => {
    stub(json({ error: { message: "a key called laptop exists already (remove it first)" } }, 400))
    await expect(createKey(BASE, "k", "laptop", [])).rejects.toThrow("exists already")
    stub(json({ status: "created" }))
    await expect(createKey(BASE, "k", "laptop", [])).rejects.toThrow("did not include the key")
  })

  it("removes with POST /v1/keys/delete, and a key that is gone already is a success", async () => {
    const fetchMock = stub(json({ status: "removed" }))
    await deleteKey(BASE, "secret", "laptop")
    expect(fetchMock.mock.calls[0][0]).toBe("http://localhost:8000/v1/keys/delete")
    expect(JSON.parse(fetchMock.mock.calls[0][1].body)).toEqual({ name: "laptop" })
    stub(json({ error: { message: "No key is called laptop." } }, 404))
    await expect(deleteKey(BASE, "k", "laptop")).resolves.toBeUndefined()
    stub(json({ error: { message: "nope" } }, 500))
    await expect(deleteKey(BASE, "k", "laptop")).rejects.toThrow("nope")
  })
})
