/* Which of the router's tool groups a chat offers the model (docs/builtin-tools.md, "The tools"). The Tools switch used to send `colibri_tools: true`, which
   puts every enabled tool in front of the model in every turn (13 tools cost about 1,600 tokens on Qwen3-Coder's tokenizer). A person can now tick the groups
   they want: web, files, git, write. `colibri_tools` takes group names, so the request names the ticked ones; with every enabled group ticked it stays `true`,
   as before.

   What is kept is the groups turned OFF, not the ones turned on, so a group the router starts offering later is on until someone says otherwise.
   Plain data in, plain data out: tested without React. */

import { enabledTools, type ToolsListing } from "./tools"

/* The order the groups are listed in, as the docs have them. A group the router has that is not here follows, in name order. */
export const GROUP_ORDER = ["web", "files", "git", "write"]

/* The groups that have at least one tool the router has on (the policy decides: no folder allowed, no files or git; no web switch, no web). */
export function enabledGroups(listing: ToolsListing): string[] {
  const present = new Set(enabledTools(listing).map((tool) => tool.group))
  return [...GROUP_ORDER.filter((group) => present.has(group)), ...[...present].filter((group) => !GROUP_ORDER.includes(group)).sort()]
}

/* The groups kept in the browser, as a comma-separated list of the ones turned off. */
export function parseOff(raw: string): string[] {
  return raw.split(",").map((group) => group.trim()).filter(Boolean)
}

export function formatOff(off: string[]): string {
  return off.join(",")
}

/* The enabled groups that are ticked. */
export function chosenGroups(listing: ToolsListing, off: string[]): string[] {
  return enabledGroups(listing).filter((group) => !off.includes(group))
}

/* What a chat request sends as `colibri_tools`: `true` when every enabled group is ticked (the router offers whatever is on, as it always did), the ticked
   groups when some are not, nothing when none is (there is nothing to offer). */
export function toolsRequest(listing: ToolsListing, off: string[]): true | string[] | undefined {
  const all = enabledGroups(listing)
  const chosen = all.filter((group) => !off.includes(group))
  if (!chosen.length) return undefined
  return chosen.length === all.length ? true : chosen
}

/* The list of groups turned off after a press on `group`. The last ticked group cannot be turned off (the Tools switch is how to turn them all off), so
   a chat with the switch on always offers something. */
export function toggleGroup(listing: ToolsListing, off: string[], group: string): string[] {
  const chosen = chosenGroups(listing, off)
  if (chosen.includes(group)) return chosen.length === 1 ? off : [...off.filter((g) => g !== group), group]
  return off.filter((g) => g !== group)
}
