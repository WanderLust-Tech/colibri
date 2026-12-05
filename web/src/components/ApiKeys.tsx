import { useEffect, useRef, useState } from "react"
import { KeyRound } from "lucide-react"

import { Button } from "@/components/ui/button"
import { useLocale } from "@/i18n"
import { createKey, deleteKey, listKeys } from "@/lib/api"
import { NO_KEYS, chosenTools, keyNameError, scopeText, type KeyListing, type MadeKey } from "@/lib/keys"

interface ViewProps {
  listing: KeyListing
  /* A change is on its way to the router: nothing can be pressed. */
  busy: boolean
  /* The router's message for what it refused, or the form's own. */
  error: string
  name: string
  ticked: string[]
  /* The key just made. The router shows it once; this is the only place it is. */
  made: MadeKey | null
  copied: boolean
  /* The key whose removal is being asked about. */
  confirming: string | null
  onName: (value: string) => void
  onTick: (group: string, on: boolean) => void
  onMake: () => void
  onAskRemove: (name: string | null) => void
  onRemove: (name: string) => void
  onCopy: () => void
  onDone: () => void
}

const when = (created: number) => created > 0 ? new Date(created * 1000).toLocaleDateString() : "?"

/* The router's keys of their own, with the controls to make and remove them. All state lives in ApiKeys below; this only draws. */
export function ApiKeysView({ listing, busy, error, name, ticked, made, copied, confirming, onName, onTick, onMake, onAskRemove, onRemove, onCopy, onDone }: ViewProps) {
  const { t } = useLocale()
  if (!listing.available) return null
  /* A key file that is not valid refuses every extra key; the router will not edit it, so say so instead of offering buttons that can only fail. */
  const locked = busy || !!listing.problem
  const none = t("keys.noTools")
  return (
    <section className="side-section tools-policy api-keys" aria-busy={busy}>
      <div className="section-title"><KeyRound className="size-3.5" /> {t("keys.title")}</div>
      <p className="field-help">{t("keys.intro")}</p>
      {listing.problem && <p className="field-help model-error" role="alert">{t("keys.problem", { message: listing.problem })}</p>}

      {made && (
        <div className="key-made" role="status">
          <strong>{t("keys.madeTitle", { name: made.name })}</strong>
          <code className="key-secret" data-testid="made-key">{made.key}</code>
          <p className="field-help">{t("keys.madeHelp")}</p>
          <span className="tools-actions">
            <Button type="button" size="sm" variant="secondary" onClick={onCopy}>{t(copied ? "keys.copied" : "keys.copy")}</Button>
            <Button type="button" size="sm" onClick={onDone}>{t("keys.done")}</Button>
          </span>
        </div>
      )}

      {listing.keys.length === 0 ? (
        <p className="field-help tools-empty">{t("keys.empty")}</p>
      ) : (
        <ul className="model-list tools-folders">
          {listing.keys.map((key) => (
            <li key={key.name} className="tools-folder">
              <code className="tools-path">{key.name}</code>
              <span className="tools-badge">{scopeText(key.tools, none)}</span>
              <span className="field-help">{t("keys.made", { date: when(key.created) })}</span>
              <span className="tools-actions">
                {confirming === key.name ? (
                  <>
                    <span className="field-help">{t("keys.confirm", { name: key.name })}</span>
                    <Button type="button" size="sm" variant="secondary" disabled={locked} aria-label={t("keys.yesFor", { name: key.name })} onClick={() => onRemove(key.name)}>{t("keys.yes")}</Button>
                    <Button type="button" size="sm" variant="secondary" onClick={() => onAskRemove(null)}>{t("keys.no")}</Button>
                  </>
                ) : (
                  <Button type="button" size="sm" variant="secondary" disabled={locked} aria-label={t("keys.removeFor", { name: key.name })} onClick={() => onAskRemove(key.name)}>{t("keys.remove")}</Button>
                )}
              </span>
            </li>
          ))}
        </ul>
      )}

      <form className="tools-add" onSubmit={(event) => { event.preventDefault(); onMake() }}>
        <input type="text" className="tools-input" value={name} disabled={locked} spellCheck={false} autoComplete="off" maxLength={32}
          aria-label={t("keys.nameLabel")} placeholder={t("keys.namePlaceholder")} onChange={(event) => onName(event.target.value)} />
        {listing.groups.map((group) => (
          <label key={group} className="tools-write">
            <input type="checkbox" checked={ticked.includes(group)} disabled={locked} onChange={(event) => onTick(group, event.target.checked)} /> {t(`keys.group.${group}`)}
          </label>
        ))}
        <Button type="submit" size="sm" disabled={locked || !name.trim()}>{t("keys.make")}</Button>
      </form>
      <p className="field-help">{t("keys.formHint")}</p>
      {error && <p className="tool-problem" role="alert">{error}</p>}
      {busy && <p className="field-help" role="status">{t("keys.saving")}</p>}
    </section>
  )
}

interface Props {
  baseUrl: string
  apiKey: string
}

export function ApiKeys({ baseUrl, apiKey }: Props) {
  const { t } = useLocale()
  const [listing, setListing] = useState<KeyListing>(NO_KEYS)
  const [name, setName] = useState("")
  const [ticked, setTicked] = useState<string[]>([])
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState("")
  const [made, setMade] = useState<MadeKey | null>(null)
  const [copied, setCopied] = useState(false)
  const [confirming, setConfirming] = useState<string | null>(null)
  const latest = useRef({ baseUrl, apiKey })
  latest.current = { baseUrl, apiKey }

  const refresh = async () => {
    try { setListing(await listKeys(latest.current.baseUrl, latest.current.apiKey)) } catch { setListing(NO_KEYS) }
  }
  useEffect(() => {
    const controller = new AbortController()
    listKeys(baseUrl, apiKey, controller.signal).then(setListing, () => { if (!controller.signal.aborted) setListing(NO_KEYS) })
    return () => controller.abort()
  }, [baseUrl, apiKey])

  const make = async () => {
    const problem = keyNameError(name, listing.keys)
    if (problem) { setError(t(`keys.error.${problem}`)); return }
    setBusy(true); setError("")
    try {
      const key = await createKey(baseUrl, apiKey, name.trim(), chosenTools(ticked, listing.groups))
      setMade(key); setCopied(false); setName(""); setTicked([])
      await refresh()
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason))
    } finally {
      setBusy(false)
    }
  }
  const remove = async (target: string) => {
    setBusy(true); setError(""); setConfirming(null)
    try {
      await deleteKey(baseUrl, apiKey, target)
      if (made?.name === target) setMade(null)
      await refresh()
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason))
    } finally {
      setBusy(false)
    }
  }
  const copy = async () => {
    try { await navigator.clipboard.writeText(made?.key ?? ""); setCopied(true) } catch { /* no clipboard here: the key is on screen to select */ }
  }
  return <ApiKeysView listing={listing} busy={busy} error={error} name={name} ticked={ticked} made={made} copied={copied} confirming={confirming}
    onName={(value) => { setName(value); setError("") }}
    onTick={(group, on) => setTicked((current) => on ? [...current.filter((g) => g !== group), group] : current.filter((g) => g !== group))}
    onMake={() => { void make() }} onAskRemove={setConfirming} onRemove={(target) => { void remove(target) }}
    onCopy={() => { void copy() }} onDone={() => { setMade(null); setCopied(false) }} />
}
