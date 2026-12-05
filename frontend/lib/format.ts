/**
 * Shared financial formatting utilities for Indian equity and SME views.
 */

/**
 * Format a numeric value as a signed Indian Rupee string (e.g. `+₹1,234.50` or `-₹5,667.3`).
 * Prevents malformed outputs such as `+₹-5,667.3` when values are negative.
 */
export function formatSignedInr(
  value: number | null | undefined,
  maximumFractionDigits = 2,
  minimumFractionDigits = 0,
): string {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return '—'
  }
  const num = Number(value)
  const sign = num > 0 ? '+' : num < 0 ? '-' : ''
  const formatted = Math.abs(num).toLocaleString('en-IN', {
    minimumFractionDigits,
    maximumFractionDigits,
  })
  return `${sign}₹${formatted}`
}

/**
 * Format a percentage value with an explicit leading sign when non-zero.
 */
export function formatSignedPct(
  value: number | null | undefined,
  decimals = 2,
): string {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return '—'
  }
  const num = Number(value)
  const sign = num > 0 ? '+' : num < 0 ? '-' : ''
  return `${sign}${Math.abs(num).toFixed(decimals)}%`
}
