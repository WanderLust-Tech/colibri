import { afterEach, describe, expect, it, vi } from "vitest"

import { streamChat } from "./api"
import de from "../i18n/de"
import en from "../i18n/en"
import id from "../i18n/id"
import it_ from "../i18n/it"
import zhCN from "../i18n/zh-CN"
import zhTW from "../i18n/zh-TW"
import { chosenGroups, enabledGroups, formatOff, parseOff, toggleGroup, toolsRequest } from "./toolGroups"
import { NO_TOOLS, type ToolInfo, type ToolsListing } from "./tools"

const tool = (name: string, group: string, enabled = true): ToolInfo => ({ name, description: name, group, readOnly: group !== "write", enabled })
const listing = (tools: ToolInfo[]): ToolsListing => ({ available: true, tools, policy: null, problem: null, path: null })
/* What the router lists when a folder is allowed for writing and the web is on: every group. */
const ALL = listing([
  tool("web_fetch", "web"), tool("files_read", "files"), tool("files_list", "files"), tool("git_log", "git"), tool("files_write", "write"),
])

describe("which groups there are to pick from", () => {
  it("are the groups with at least one tool on, in the order of the docs", () => {
    expect(enabledGroups(ALL)).toEqual(["web", "files", "git", "write"])
    const shuffled = listing([tool("git_log", "git"), tool("web_fetch", "web"), tool("files_read", "files")])
    expect(enabledGroups(shuffled)).toEqual(["web", "files", "git"])
  })

  it("leaves out a group whose tools are all off, as the policy turns them (no folder, no web)", () => {
    const webOnly = listing([tool("web_fetch", "web"), tool("files_read", "files", false), tool("git_log", "git", false)])
    expect(enabledGroups(webOnly)).toEqual(["web"])
    expect(enabledGroups(listing([tool("web_fetch", "web", false)]))).toEqual([])
    expect(enabledGroups(NO_TOOLS)).toEqual([])
  })

  it("keeps a group of a later router, after the known ones", () => {
    expect(enabledGroups(listing([tool("z", "zeta"), tool("a", "alpha"), tool("web_fetch", "web")]))).toEqual(["web", "alpha", "zeta"])
  })
})

describe("what is kept in the browser", () => {
  it("is the groups turned off, as a comma list", () => {
    expect(parseOff("")).toEqual([])
    expect(parseOff("files, git,,")).toEqual(["files", "git"])
    expect(formatOff(["files", "git"])).toBe("files,git")
    expect(parseOff(formatOff(["web"]))).toEqual(["web"])
  })

  it("starts with every group ticked, a later one included", () => {
    expect(chosenGroups(ALL, [])).toEqual(["web", "files", "git", "write"])
    expect(chosenGroups(ALL, ["files"])).toEqual(["web", "git", "write"])
    expect(chosenGroups(ALL, ["gone-group"])).toEqual(["web", "files", "git", "write"])      // a group that is not offered any more costs nothing
  })
})

describe("what the request sends", () => {
  it("is true while every enabled group is ticked, so nothing changes for the person who never opens the picker", () => {
    expect(toolsRequest(ALL, [])).toBe(true)
    expect(toolsRequest(ALL, ["gone-group"])).toBe(true)
  })

  it("is the ticked groups when some are off", () => {
    expect(toolsRequest(ALL, ["files"])).toEqual(["web", "git", "write"])
    expect(toolsRequest(ALL, ["web", "git", "write"])).toEqual(["files"])
  })

  it("is the whole set when it has one group, ticked", () => {
    const one = listing([tool("web_fetch", "web")])
    expect(toolsRequest(one, [])).toBe(true)
  })

  it("is nothing when no group is ticked or none is on", () => {
    expect(toolsRequest(ALL, ["web", "files", "git", "write"])).toBeUndefined()
    expect(toolsRequest(NO_TOOLS, [])).toBeUndefined()
  })
})

describe("pressing a group", () => {
  it("turns it off and on again", () => {
    let off: string[] = []
    off = toggleGroup(ALL, off, "files")
    expect(off).toEqual(["files"])
    off = toggleGroup(ALL, off, "write")
    expect(off).toEqual(["files", "write"])
    off = toggleGroup(ALL, off, "files")
    expect(off).toEqual(["write"])
  })

  it("never turns the last ticked group off", () => {
    const off = ["web", "files", "write"]
    expect(chosenGroups(ALL, off)).toEqual(["git"])
    expect(toggleGroup(ALL, off, "git")).toEqual(off)
    expect(toolsRequest(ALL, toggleGroup(ALL, off, "git"))).toEqual(["git"])
  })

  it("does not repeat a group", () => {
    expect(toggleGroup(ALL, ["files"], "web")).toEqual(["files", "web"])
    expect(new Set(toggleGroup(ALL, ["files", "web"], "git")).size).toBe(3)
  })
})

describe("the chat request", () => {
  afterEach(() => { vi.unstubAllGlobals() })
  async function body(tools?: boolean | string[]) {
    const fetchMock = vi.fn().mockResolvedValue(new Response("data: [DONE]\n\n", { headers: { "content-type": "text/event-stream" } }))
    vi.stubGlobal("fetch", fetchMock)
    await streamChat({ baseUrl: "http://localhost:8000/v1", apiKey: "", model: "m", messages: [], temperature: 0, maxTokens: 8, enableThinking: false,
      tools, signal: new AbortController().signal, onDelta: () => undefined })
    return JSON.parse(fetchMock.mock.calls[0][1].body as string) as Record<string, unknown>
  }

  it("sends colibri_tools true, the groups, or nothing", async () => {
    expect((await body(true)).colibri_tools).toBe(true)
    expect((await body(["web", "git"])).colibri_tools).toEqual(["web", "git"])
    expect(await body(undefined)).not.toHaveProperty("colibri_tools")
    expect(await body(false)).not.toHaveProperty("colibri_tools")
  })
})

describe("the words", () => {
  const KEYS = Object.keys(en).filter((key) => key.startsWith("tools.group"))
  it("are in every language, with the same placeholders", () => {
    expect(KEYS.sort()).toEqual(["tools.group.files", "tools.group.git", "tools.group.web", "tools.group.write", "tools.groupHelp", "tools.groupsLabel"])
    const holes = (text: string) => (text.match(/\{\{\w+\}\}/g) ?? []).sort().join(",")
    for (const [code, dict] of Object.entries({ de, id, it: it_, "zh-CN": zhCN, "zh-TW": zhTW }) as Array<[string, Record<string, string>]>) {
      for (const key of KEYS) {
        expect(dict[key], `${code} ${key}`).toBeTruthy()
        expect(holes(dict[key]), `${code} ${key}`).toBe(holes((en as Record<string, string>)[key]))
      }
    }
  })
})
