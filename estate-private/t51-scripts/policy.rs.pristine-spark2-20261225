/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Expected useful value per time over prepared physical execution shapes.

use super::{
    utility::{LaneValue, ServicePrice, ValueRate, best_cohort, best_two_stage_cohort},
    *,
};

pub(super) struct PackedCohort {
    pub(super) mask: u64,
    pub(super) promoted_mask: u64,
    pub(super) lengths: [usize; REQUEST_LANES],
    pub(super) total_work: usize,
    pub(super) total_value: f64,
}

impl PackedCohort {
    pub(super) fn selected(&self) -> usize {
        self.mask.count_ones() as usize
    }

    pub(super) fn promoted_count(&self) -> usize {
        self.promoted_mask.count_ones() as usize
    }
}

/// Which overdue request the TTFT guard protects first.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum TtftOrder {
    /// The request that arrived first.
    #[default]
    Oldest,
    /// The request with the fewest remaining prompt chunks (arrival breaks ties), so a short
    /// request arriving while long prompts load is served by the next guarded round. Every
    /// guarded prompt round given to a request other than the oldest overdue one is followed by
    /// a guarded round owed to the oldest, so the oldest keeps at least every second guarded
    /// round and no first token waits forever behind a stream of shorter requests.
    Shortest,
}

#[derive(Clone, Debug)]
pub struct PolicyConfig {
    pub output_token_value: f64,
    pub token_fairness: f64,
    pub delivery_fairness: f64,
    pub decode_age_price: f64,
    pub terminal_value: f64,
    pub terminal_age_price: f64,
    pub adaptation_ms: f64,
    pub estimate_ttl_ns: u64,
    pub adaptive_verification_alpha: f64,
    /// Optional per-batch `(max_batch, alpha)` schedule with strictly ascending positive batch
    /// limits and finite positive exponents. When non-empty, `alpha_for_batch` picks the first
    /// entry with `batch <= max_batch` and falls back to the last entry for larger batches; when
    /// empty, `adaptive_verification_alpha` applies to every batch size.
    pub adaptive_verification_alpha_by_batch: Vec<(usize, f64)>,
    pub checkpoint_extra_work_fraction: f64,
    /// Wait since arrival after which a request still awaiting its first token takes the next
    /// round; zero disables the guard.
    pub ttft_target_ms: f64,
    /// Largest prefill chunk a guarded round may use; zero allows the largest prepared one.
    pub ttft_max_chunk: usize,
    /// Rounds other work may take between two guarded rounds of one overdue request.
    pub ttft_decode_interleave: u32,
    /// Which overdue request the guard serves: the oldest, or the one closest to its first token.
    pub ttft_order: TtftOrder,
    /// Absorb a short final message segment into the preceding prefill chunk when
    /// `!RequestSpec::preserve_message_anchor` (i.e. when the frontend indicates the generation
    /// prompt re-renders identically in subsequent turns; default: false).
    pub prefill_tail_merge: bool,
    /// Rebalance a penultimate single-request prefill chunk when remaining tokens would leave a
    /// short trailing partial chunk (`chunk_size < remaining < chunk_size + min(4096, chunk_size / 4)`),
    /// splitting across two balanced page-aligned catalog chunks (default: false).
    pub prefill_tail_balance: bool,
    /// A prefill piece shorter than this many tokens joins the pieces after it instead of
    /// running as its own prefill graph; zero (default) keeps one graph per message piece.
    pub prefill_merge_min_rows: usize,
    pub coalescing_horizon_tokens: f64,
}

impl Default for PolicyConfig {
    fn default() -> Self {
        Self {
            output_token_value: 64.0,
            token_fairness: 16.0,
            delivery_fairness: 4.0,
            decode_age_price: 0.1,
            terminal_value: 256.0,
            terminal_age_price: 1.0,
            adaptation_ms: 100.0,
            estimate_ttl_ns: 30_000_000_000,
            checkpoint_extra_work_fraction: 0.05,
            adaptive_verification_alpha: 1.0,
            adaptive_verification_alpha_by_batch: Vec::new(),
            ttft_target_ms: 0.0,
            ttft_max_chunk: 0,
            ttft_decode_interleave: 1,
            ttft_order: TtftOrder::Oldest,
            prefill_tail_merge: false,
            prefill_tail_balance: false,
            prefill_merge_min_rows: 0,
            coalescing_horizon_tokens: 64.0,
        }
    }
}

impl PolicyConfig {
    /// Prefer token throughput with token-service fairness, without pricing
    /// the frequency of output bursts or their age separately.
    pub fn throughput() -> Self {
        Self { delivery_fairness: 0.0, decode_age_price: 0.0, ..Self::default() }
    }

    pub fn validate(&self) -> Result<()> {
        if !self.checkpoint_extra_work_fraction.is_finite()
            || !(0.0..=1.0).contains(&self.checkpoint_extra_work_fraction)
        {
            return Err("checkpoint extra work fraction must be finite and within 0..=1".into());
        }
        if !self.adaptive_verification_alpha.is_finite()
            || self.adaptive_verification_alpha <= 0.0
        {
            return Err("adaptive verification alpha must be finite and greater than zero".into());
        }
        let mut previous_batch = 0usize;
        for &(max_batch, alpha) in &self.adaptive_verification_alpha_by_batch {
            if max_batch <= previous_batch || !alpha.is_finite() || alpha <= 0.0 {
                return Err("adaptive verification alpha schedule must use strictly ascending positive batch limits and finite positive values".into());
            }
            previous_batch = max_batch;
        }
        if !self.output_token_value.is_finite()
            || self.output_token_value <= 0.0
            || !self.adaptation_ms.is_finite()
            || self.adaptation_ms <= 0.0
            || self.estimate_ttl_ns == 0
            || [
                self.token_fairness,
                self.delivery_fairness,
                self.decode_age_price,
                self.terminal_value,
                self.terminal_age_price,
                self.ttft_target_ms,
                self.coalescing_horizon_tokens,
            ]
            .into_iter()
            .any(|v| !v.is_finite() || v < 0.0)
        {
            return Err("invalid scheduler utility coefficients or estimation intervals".into());
        }
        Ok(())
    }

    /// Balanced service, but a prompt waiting 50 ms for its first token takes the next round.
    pub fn interactive() -> Self {
        Self { ttft_target_ms: 50.0, ..Self::default() }
    }

    /// Adaptive verification exponent for a physical round batch capacity.
    pub fn alpha_for_batch(&self, batch: usize) -> f64 {
        if self.adaptive_verification_alpha_by_batch.is_empty() {
            return self.adaptive_verification_alpha;
        }
        self.adaptive_verification_alpha_by_batch
            .iter()
            .find(|&&(max_batch, _)| batch <= max_batch)
            .or_else(|| self.adaptive_verification_alpha_by_batch.last())
            .map_or(self.adaptive_verification_alpha, |&(_, alpha)| alpha)
    }

    /// Parse either a single positive finite exponent (`0.8`) or a comma-separated
    /// `max_batch:alpha` schedule with strictly ascending positive batch limits
    /// (`8:0.8,16:0.55`).
    pub fn parse_adaptive_verification_alpha(
        spec: &str,
    ) -> std::result::Result<(f64, Vec<(usize, f64)>), String> {
        if !spec.contains(':') && !spec.contains(',') {
            let alpha = spec
                .parse::<f64>()
                .ok()
                .filter(|v| v.is_finite() && *v > 0.0)
                .ok_or_else(|| {
                    "adaptive verification alpha must be finite and greater than zero".to_owned()
                })?;
            return Ok((alpha, Vec::new()));
        }
        let mut schedule = Vec::new();
        let mut previous_batch = 0usize;
        for entry in spec.split(',') {
            let Some((batch_text, alpha_text)) = entry.split_once(':') else {
                return Err(
                    "adaptive verification alpha schedule entries must use max_batch:alpha"
                        .to_owned(),
                );
            };
            let max_batch = batch_text.parse::<usize>().ok().filter(|&b| b > 0).ok_or_else(|| {
                "adaptive verification alpha schedule batch limits must be positive integers"
                    .to_owned()
            })?;
            if max_batch <= previous_batch {
                return Err(
                    "adaptive verification alpha schedule batch limits must be strictly ascending"
                        .to_owned(),
                );
            }
            let alpha = alpha_text
                .parse::<f64>()
                .ok()
                .filter(|v| v.is_finite() && *v > 0.0)
                .ok_or_else(|| {
                    "adaptive verification alpha schedule values must be finite and greater than zero"
                        .to_owned()
                })?;
            previous_batch = max_batch;
            schedule.push((max_batch, alpha));
        }
        Ok((schedule[0].1, schedule))
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct RequestAccounting {
    pub arrival_ns: u64,
    pub last_progress_ns: u64,
    pub first_output_wait_ns: u64,
    pub last_output_ns: Option<u64>,
    pub terminal_since_ns: Option<u64>,
    pub last_output_fence: Option<Fence>,
    pub published_deliveries: u64,
    pub committed_prefill_tokens: u64,
    pub committed_output_tokens: u64,
    pub(super) pending_publication_fence: Option<Fence>,
    pub(super) service: service::ServiceAccounting,
}

impl RequestAccounting {
    pub(super) fn credit(
        &mut self,
        prefill: u64,
        output: u32,
        now: u64,
        preserve_first_output_wait: bool,
    ) {
        self.committed_prefill_tokens += prefill;
        self.committed_output_tokens += u64::from(output);
        if prefill != 0 || output != 0 {
            self.last_progress_ns = now;
            if !preserve_first_output_wait {
                self.first_output_wait_ns = now;
            }
        }
    }
}

#[derive(Clone, Copy)]
struct PrefillDiscoveryFit {
    natural_fit: usize,
    seed: (usize, GraphKind),
}

#[derive(Clone, Copy, Default)]
struct PrefillSlotPlan {
    ready: bool,
    cut: Option<usize>,
    terminal_only: bool,
    fit: Option<Option<PrefillDiscoveryFit>>,
}

pub(super) const PREFILL_COVER_UNIT: usize = 64;

fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

#[derive(Clone, Copy)]
struct PrefillCoverShape {
    capacity: usize,
    units: usize,
    in_terminal: bool,
    prefill: Option<cost::PrefillPredictor>,
    terminal: Option<cost::PrefillPredictor>,
}

pub(super) struct PrefillCoverCatalog {
    shapes: Vec<PrefillCoverShape>,
    unit: usize,
    has_terminal_catalog: bool,
    supports_forward_band: bool,
    terminal_window: usize,
    max_capacity: usize,
    max_terminal_capacity: usize,
    largest_units: usize,
    all_constant: bool,
    all_fill_constant: bool,
}

impl PrefillCoverCatalog {
    fn from_shape_predictors(
        entries: impl ExactSizeIterator<
            Item = (
                usize,
                bool,
                Option<cost::PrefillPredictor>,
                Option<cost::PrefillPredictor>,
            ),
        >,
        terminal_window: usize,
    ) -> Option<Self> {
        if entries.len() == 0 {
            return None;
        }
        let mut shapes = Vec::with_capacity(entries.len());
        let mut unit = 0usize;
        let mut has_terminal_catalog = false;
        let mut max_capacity = 0usize;
        let mut max_terminal_capacity = 0usize;
        let mut largest_measured_cap = 0usize;
        let mut all_constant = true;
        let mut all_fill_constant = true;
        for (capacity, in_terminal, prefill, terminal) in entries {
            if capacity == 0 || !capacity.is_multiple_of(PREFILL_COVER_UNIT) {
                return None;
            }
            unit = if unit == 0 {
                capacity
            } else {
                gcd_usize(unit, capacity)
            };
            max_capacity = max_capacity.max(capacity);
            if in_terminal {
                has_terminal_catalog = true;
                max_terminal_capacity = max_terminal_capacity.max(capacity);
            }
            let prefill = prefill.filter(|p| p.has_positive_fill());
            let terminal = if in_terminal {
                terminal.filter(|p| p.has_positive_fill())
            } else {
                None
            };
            for p in prefill.into_iter().chain(terminal) {
                largest_measured_cap = largest_measured_cap.max(capacity);
                if p.full_chunk_affine().exact_constant_ns.is_none() {
                    all_constant = false;
                }
                if !p.is_constant() {
                    all_fill_constant = false;
                }
            }
            shapes.push(PrefillCoverShape {
                capacity,
                units: 0,
                in_terminal,
                prefill,
                terminal,
            });
        }
        if largest_measured_cap == 0 || unit == 0 {
            return None;
        }
        for shape in &mut shapes {
            shape.units = shape.capacity / unit;
        }
        let largest_units = largest_measured_cap / unit;
        let terminal_window = if has_terminal_catalog {
            terminal_window
        } else {
            0
        };
        let supports_forward_band = !has_terminal_catalog
            || (max_terminal_capacity == max_capacity
                && terminal_window < max_capacity
                && shapes
                    .iter()
                    .all(|shape| shape.capacity <= terminal_window || shape.in_terminal));
        Some(Self {
            shapes,
            unit,
            has_terminal_catalog,
            supports_forward_band,
            terminal_window,
            max_capacity,
            max_terminal_capacity,
            largest_units,
            all_constant,
            all_fill_constant,
        })
    }

    pub(super) fn build(scheduler: &RequestScheduler, prompt_logprobs: bool) -> Option<Self> {
        let (catalog, kind, has_terminal_catalog) = if prompt_logprobs {
            (&scheduler.scored_prefill_catalog, GraphKind::ScoredPrefill, false)
        } else {
            (
                &scheduler.prefill_catalog,
                GraphKind::Prefill,
                !scheduler.terminal_prefill_catalog.is_empty(),
            )
        };
        let terminal_window = if has_terminal_catalog {
            scheduler.terminal_prefill_window()
        } else {
            0
        };
        Self::from_shape_predictors(
            catalog.iter().map(|&capacity| {
                let in_terminal = has_terminal_catalog
                    && scheduler.terminal_prefill_catalog.binary_search(&capacity).is_ok();
                let prefill = scheduler.costs.prefill_predictor(kind, capacity);
                let terminal = in_terminal
                    .then(|| scheduler.costs.prefill_predictor(GraphKind::TerminalPrefill, capacity))
                    .flatten();
                (capacity, in_terminal, prefill, terminal)
            }),
            terminal_window,
        )
    }

    pub(super) fn from_catalog_costs(
        catalog: &[checkpoints::PrefillCatalogCost],
        terminal_window: usize,
    ) -> Option<Self> {
        Self::from_shape_predictors(
            catalog.iter().map(|entry| {
                (
                    entry.capacity,
                    entry.has_terminal,
                    entry.non_terminal,
                    entry.terminal,
                )
            }),
            terminal_window,
        )
    }

    pub(super) fn unit(&self) -> usize {
        self.unit
    }

    pub(super) fn tail_units(&self) -> usize {
        (3 * self.largest_units)
            .max(self.terminal_window.div_ceil(self.unit) + self.largest_units)
    }

    pub(super) fn tail_tokens(&self) -> usize {
        self.tail_units() * self.unit
    }

    pub(super) fn all_constant(&self) -> bool {
        self.all_constant
    }

    pub(super) fn all_fill_constant(&self) -> bool {
        self.all_fill_constant
    }

    pub(super) fn terminal_window(&self) -> usize {
        self.terminal_window
    }

    pub(super) fn supports_forward_band(&self) -> bool {
        self.supports_forward_band
    }

    pub(super) fn forward_band_needed_u(&self, start: usize, end: usize) -> Option<usize> {
        debug_assert!(self.supports_forward_band());
        let rem = end - start;
        if !self.has_terminal_catalog {
            Some((rem - 1) / self.unit)
        } else if rem <= self.max_capacity {
            None
        } else {
            let threshold = end - self.max_capacity;
            Some((threshold - 1 - start) / self.unit)
        }
    }

    pub(super) fn solve_dp_into(
        &self,
        start: usize,
        end: usize,
        age_price: f64,
        dp: &mut Vec<[u64; 2]>,
    ) -> usize {
        let rem = end.saturating_sub(start);
        let units = rem.div_ceil(self.unit);
        dp.clear();
        dp.resize(units + 1, [u64::MAX; 2]);
        dp[units] = [0, 0];
        let def_states = if self.has_terminal_catalog { 2 } else { 1 };
        for idx in (0..units).rev() {
            let pos = start + idx * self.unit;
            let pos_rem = end - pos;
            for def_idx in 0..def_states {
                let cur_deferred = def_idx != 0;
                let terminal_only = self.has_terminal_catalog
                    && age_price == 0.0
                    && if cur_deferred {
                        pos_rem <= self.max_terminal_capacity
                    } else {
                        pos_rem <= self.max_capacity
                            && self
                                .shapes
                                .iter()
                                .find(|s| s.capacity >= pos_rem)
                                .is_some_and(|s| s.in_terminal)
                    };
                let mut best = u64::MAX;
                for shape in &self.shapes {
                    let w = pos_rem.min(shape.capacity);
                    let next_pos = pos + w;
                    let next_idx = if next_pos >= end {
                        units
                    } else {
                        idx + shape.units
                    };
                    let (pred, next_def_idx) = if !self.has_terminal_catalog {
                        (shape.prefill, 0)
                    } else if !shape.in_terminal {
                        if cur_deferred || terminal_only {
                            continue;
                        }
                        (shape.prefill, 0)
                    } else {
                        let needs_terminal = next_pos >= end
                            || (self.terminal_window > 0
                                && end - next_pos <= self.terminal_window);
                        if needs_terminal {
                            (shape.terminal, 0)
                        } else {
                            if terminal_only {
                                continue;
                            }
                            (shape.prefill, 1)
                        }
                    };
                    let Some(pred) = pred else {
                        continue;
                    };
                    let tail = dp[next_idx][next_def_idx];
                    if tail == u64::MAX {
                        continue;
                    }
                    let ns = pred.predict(w, pos as u64);
                    if ns == 0 {
                        continue;
                    }
                    if let Some(sum) = ns.checked_add(tail) {
                        best = best.min(sum);
                    }
                }
                dp[idx][def_idx] = best;
            }
        }
        units
    }

    pub(super) fn solve_dp(&self, start: usize, end: usize, age_price: f64) -> Vec<[u64; 2]> {
        let mut dp = Vec::new();
        self.solve_dp_into(start, end, age_price, &mut dp);
        dp
    }

    /// Extends a 2-column full-chunk non-terminal forward DP anchored at
    /// `(start, start_deferred)` through unit index `needed_u`, returning the number of newly
    /// computed units.
    pub(super) fn extend_forward_dp(
        &self,
        start: usize,
        start_deferred: bool,
        needed_u: usize,
        fwd: &mut Vec<[u64; 2]>,
    ) -> usize {
        if fwd.is_empty() {
            let init = if self.has_terminal_catalog && start_deferred {
                [u64::MAX, 0]
            } else {
                [0, u64::MAX]
            };
            fwd.push(init);
        }
        let old_len = fwd.len();
        if old_len > needed_u {
            return 0;
        }
        fwd.reserve(needed_u + 1 - old_len);
        for u in old_len..=needed_u {
            let mut best = [u64::MAX; 2];
            for shape in &self.shapes {
                if shape.units <= u {
                    let prev_u = u - shape.units;
                    let Some(pred) = shape.prefill else {
                        continue;
                    };
                    let (prev, next_def) = if !self.has_terminal_catalog || !shape.in_terminal {
                        (fwd[prev_u][0], 0)
                    } else {
                        (fwd[prev_u][0].min(fwd[prev_u][1]), 1)
                    };
                    if prev != u64::MAX {
                        let pos = start + prev_u * self.unit;
                        let ns = pred.predict(shape.capacity, pos as u64);
                        if ns != 0
                            && let Some(sum) = prev.checked_add(ns)
                        {
                            best[next_def] = best[next_def].min(sum);
                        }
                    }
                }
            }
            fwd.push(best);
        }
        needed_u + 1 - old_len
    }

    /// Answers `solve_dp(start, end, 0.0)[0][def_idx]` from an extended forward full-chunk
    /// table anchored at `(start, start_deferred)`. Requires `self.supports_forward_band()`
    /// and `start < end`. Returns `(best_ns, window_dp_units)`.
    pub(super) fn query_forward_band(
        &self,
        start: usize,
        end: usize,
        start_deferred: bool,
        fwd: &[[u64; 2]],
        cross: &mut Vec<u64>,
        window_dp: &mut Vec<[u64; 2]>,
    ) -> (u64, usize) {
        debug_assert!(self.supports_forward_band());
        let rem = end - start;
        if !self.has_terminal_catalog {
            let last_u = (rem - 1) / self.unit;
            let mut best = u64::MAX;
            for shape in &self.shapes {
                let Some(pred) = shape.prefill else {
                    continue;
                };
                let min_pos = end.saturating_sub(shape.capacity);
                let min_u = min_pos.saturating_sub(start).div_ceil(self.unit);
                for u in min_u..=last_u {
                    let prev = fwd[u][0];
                    if prev == u64::MAX {
                        continue;
                    }
                    let pos = start + u * self.unit;
                    let w = end - pos;
                    let ns = pred.predict(w, pos as u64);
                    if ns != 0
                        && let Some(sum) = prev.checked_add(ns)
                    {
                        best = best.min(sum);
                    }
                }
            }
            return (best, 0);
        }
        let units = rem.div_ceil(self.unit);
        let window_start_u = rem.saturating_sub(self.terminal_window).div_ceil(self.unit);
        let window_units = if window_start_u < units {
            self.solve_dp_into(start + window_start_u * self.unit, end, 0.0, window_dp)
        } else {
            0
        };
        if rem <= self.max_capacity {
            if window_start_u == 0 {
                return (window_dp[0][usize::from(start_deferred)], window_units);
            }
            let mut best = u64::MAX;
            for shape in &self.shapes {
                if !shape.in_terminal || rem > shape.capacity.saturating_add(self.terminal_window)
                {
                    continue;
                }
                let Some(pred) = shape.terminal else {
                    continue;
                };
                let (w, tail) = if rem <= shape.capacity {
                    (rem, 0)
                } else {
                    (shape.capacity, window_dp[shape.units - window_start_u][0])
                };
                if tail == u64::MAX {
                    continue;
                }
                let ns = pred.predict(w, start as u64);
                if ns != 0
                    && let Some(sum) = ns.checked_add(tail)
                {
                    best = best.min(sum);
                }
            }
            return (best, window_units);
        }
        // With `max_terminal_capacity == max_capacity`, `terminal_window < max_capacity`,
        // and every shape above `terminal_window` in the terminal catalog:
        // - For `pos < end - max_capacity` (`u <= max_prev_u`), neither `terminal_only` nor
        //   `needs_terminal` triggers on internal edges, so `fwd` stays independent of `end`.
        // - For `end - max_capacity <= pos < end - terminal_window`
        //   (`first_last_u..window_start_u`), `terminal_only` holds for both deferred states,
        //   so every legal launch is a terminal launch finishing directly at `end` or landing
        //   inside `window_dp` (`def_idx = 0`).
        // - For `pos >= end - terminal_window` (`window_start_u..units`), `window_dp` holds
        //   the exact suffix DP.
        let threshold = end - self.max_capacity;
        let max_prev_u = (threshold - 1 - start) / self.unit;
        let first_last_u = max_prev_u + 1;
        let mid_len = window_start_u - first_last_u;
        cross.clear();
        cross.resize(mid_len, u64::MAX);
        let mut best = u64::MAX;
        for shape in &self.shapes {
            let start_prev_u = first_last_u.saturating_sub(shape.units);
            for prev_u in start_prev_u..=max_prev_u {
                let prev = if shape.in_terminal {
                    fwd[prev_u][0].min(fwd[prev_u][1])
                } else {
                    fwd[prev_u][0]
                };
                if prev == u64::MAX {
                    continue;
                }
                let dest_u = prev_u + shape.units;
                let pos = start + prev_u * self.unit;
                if dest_u < window_start_u {
                    let Some(pred) = shape.prefill else {
                        continue;
                    };
                    let ns = pred.predict(shape.capacity, pos as u64);
                    if ns != 0
                        && let Some(sum) = prev.checked_add(ns)
                    {
                        let slot = &mut cross[dest_u - first_last_u];
                        *slot = (*slot).min(sum);
                    }
                } else {
                    let tail = window_dp[dest_u - window_start_u][0];
                    if tail == u64::MAX {
                        continue;
                    }
                    let pred = if shape.in_terminal {
                        shape.terminal
                    } else {
                        shape.prefill
                    };
                    let Some(pred) = pred else {
                        continue;
                    };
                    let ns = pred.predict(shape.capacity, pos as u64);
                    if ns != 0
                        && let Some(sum) = prev.checked_add(ns).and_then(|s| s.checked_add(tail))
                    {
                        best = best.min(sum);
                    }
                }
            }
        }
        if mid_len > 0 {
            for shape in &self.shapes {
                if !shape.in_terminal {
                    continue;
                }
                let Some(pred) = shape.terminal else {
                    continue;
                };
                let min_pos =
                    end.saturating_sub(shape.capacity.saturating_add(self.terminal_window));
                let min_u = min_pos
                    .saturating_sub(start)
                    .div_ceil(self.unit)
                    .max(first_last_u);
                for dest_u in min_u..window_start_u {
                    let prev = cross[dest_u - first_last_u];
                    if prev == u64::MAX {
                        continue;
                    }
                    let pos = start + dest_u * self.unit;
                    let pos_rem = end - pos;
                    let (w, tail) = if pos_rem <= shape.capacity {
                        (pos_rem, 0)
                    } else {
                        (
                            shape.capacity,
                            window_dp[dest_u + shape.units - window_start_u][0],
                        )
                    };
                    if tail == u64::MAX {
                        continue;
                    }
                    let ns = pred.predict(w, pos as u64);
                    if ns != 0
                        && let Some(sum) = prev.checked_add(ns).and_then(|s| s.checked_add(tail))
                    {
                        best = best.min(sum);
                    }
                }
            }
        }
        (best, window_units)
    }

    fn bulk_cover_with_tail_ns(
        &self,
        mut pos: usize,
        tail_start: usize,
        tail_dp: &[[u64; 2]],
        mut cur_deferred: bool,
    ) -> Option<u64> {
        let mut total = 0u64;
        let mut steps = 0usize;
        while pos < tail_start {
            let mut best: Option<(usize, usize, u64, cost::FullChunkAffine, bool)> = None;
            for shape in &self.shapes {
                if self.has_terminal_catalog && cur_deferred && !shape.in_terminal {
                    continue;
                }
                let Some(pred) = shape.prefill else {
                    continue;
                };
                let ns = pred.predict(shape.capacity, pos as u64);
                if ns == 0 {
                    continue;
                }
                let next_deferred = self.has_terminal_catalog && shape.in_terminal;
                let better = best.is_none_or(|(b_cap, _, b_ns, _, _)| {
                    let lhs = u128::from(ns) * (b_cap as u128);
                    let rhs = u128::from(b_ns) * (shape.capacity as u128);
                    lhs < rhs || (lhs == rhs && shape.capacity < b_cap)
                });
                if better {
                    best = Some((
                        shape.capacity,
                        shape.units,
                        ns,
                        pred.full_chunk_affine(),
                        next_deferred,
                    ));
                }
            }
            let (best_cap, best_units, best_ns, best_aff, best_next_deferred) = best?;
            if best_next_deferred == cur_deferred {
                if self.all_constant {
                    let rem_units = (tail_start - pos) / self.unit;
                    let repeats = rem_units.div_ceil(best_units);
                    total = total.saturating_add(best_ns.saturating_mul(repeats as u64));
                    pos += repeats * best_cap;
                    break;
                }
                let win_inv_cap = 1.0 / best_cap as f64;
                let win_intercept = best_aff.intercept_ns * win_inv_cap;
                let win_slope = best_aff.slope_per_pos_ns * win_inv_cap;
                let mut limit_pos = tail_start;
                for shape in &self.shapes {
                    if shape.capacity == best_cap
                        || (self.has_terminal_catalog && cur_deferred && !shape.in_terminal)
                    {
                        continue;
                    }
                    let Some(pred) = shape.prefill else {
                        continue;
                    };
                    let other = pred.full_chunk_affine();
                    let other_inv_cap = 1.0 / shape.capacity as f64;
                    let other_slope = other.slope_per_pos_ns * other_inv_cap;
                    if other_slope < win_slope {
                        let diff_intercept = other.intercept_ns * other_inv_cap - win_intercept;
                        let diff_slope = win_slope - other_slope;
                        if diff_intercept <= 0.0 {
                            limit_pos = pos;
                            break;
                        }
                        let cross = (diff_intercept / diff_slope).floor();
                        if cross < limit_pos as f64 {
                            limit_pos = cross.max(pos as f64) as usize;
                        }
                    }
                }
                let chunks = if limit_pos >= tail_start {
                    ((tail_start - pos) / self.unit).div_ceil(best_units)
                } else {
                    limit_pos.saturating_sub(pos) / best_cap
                };
                if chunks > 0 {
                    let step_ns = if let Some(nanos) = best_aff.exact_constant_ns {
                        nanos.saturating_mul(chunks as u64)
                    } else {
                        let m = chunks as f64;
                        let sum = m * best_aff.intercept_ns
                            + best_aff.slope_per_pos_ns
                                * (m * pos as f64 + best_cap as f64 * (m * (m - 1.0) * 0.5));
                        if !sum.is_finite() || sum >= u64::MAX as f64 {
                            return None;
                        }
                        sum.floor().max(m) as u64
                    };
                    total = total.saturating_add(step_ns);
                    pos += chunks * best_cap;
                    steps += 1;
                    if steps > 2048 {
                        return None;
                    }
                    continue;
                }
            }
            total = total.saturating_add(best_ns);
            pos += best_cap;
            cur_deferred = best_next_deferred;
            steps += 1;
            if steps > 2048 {
                return None;
            }
        }
        let tail_idx = (pos - tail_start) / self.unit;
        let tail =
            tail_dp.get(tail_idx).copied()?[usize::from(self.has_terminal_catalog && cur_deferred)];
        (tail != u64::MAX).then_some(total.saturating_add(tail))
    }
}

pub(super) enum SlotCover {
    Unavailable,
    Exact {
        dp: Vec<[u64; 2]>,
    },
    Bulk {
        best_total: u64,
        tail_start: usize,
        tail_dp: Vec<[u64; 2]>,
    },
}

pub(super) struct PrefillCoverCache {
    ordinary: Option<Option<PrefillCoverCatalog>>,
    scored: Option<Option<PrefillCoverCatalog>>,
    pub(super) slots: [Option<SlotCover>; REQUEST_LANES],
}

impl Default for PrefillCoverCache {
    fn default() -> Self {
        Self {
            ordinary: None,
            scored: None,
            slots: std::array::from_fn(|_| None),
        }
    }
}

impl PrefillCoverCache {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn cover_pair(
        &mut self,
        scheduler: &RequestScheduler,
        slot: usize,
        prompt_logprobs: bool,
        start: usize,
        end: usize,
        start_deferred: bool,
        work: usize,
        next_deferred: bool,
        age_price: f64,
    ) -> Option<(u64, u64, bool)> {
        let slot_entry = if prompt_logprobs {
            self.scored
                .get_or_insert_with(|| PrefillCoverCatalog::build(scheduler, true))
                .as_ref()?
        } else {
            self.ordinary
                .get_or_insert_with(|| PrefillCoverCatalog::build(scheduler, false))
                .as_ref()?
        };
        if !work.is_multiple_of(slot_entry.unit) {
            return None;
        }
        let has_terminal_catalog = slot_entry.has_terminal_catalog;
        let units = end.saturating_sub(start).div_ceil(slot_entry.unit);
        let start_def_idx = usize::from(has_terminal_catalog && start_deferred);
        let next_def_idx = usize::from(has_terminal_catalog && next_deferred);
        if self.slots[slot].is_none() {
            let tail_units = slot_entry.tail_units();
            let computed = if units <= tail_units {
                let dp = slot_entry.solve_dp(start, end, age_price);
                if dp[0][start_def_idx] == u64::MAX {
                    SlotCover::Unavailable
                } else {
                    SlotCover::Exact { dp }
                }
            } else {
                let tail_start = start + (units - tail_units) * slot_entry.unit;
                let tail_dp = slot_entry.solve_dp(tail_start, end, age_price);
                match slot_entry.bulk_cover_with_tail_ns(start, tail_start, &tail_dp, start_deferred)
                {
                    Some(best_total) => SlotCover::Bulk {
                        best_total,
                        tail_start,
                        tail_dp,
                    },
                    None => SlotCover::Unavailable,
                }
            };
            self.slots[slot] = Some(computed);
        }
        match self.slots[slot].as_ref().unwrap() {
            SlotCover::Unavailable => None,
            SlotCover::Exact { dp } => {
                let best_ns = dp[0][start_def_idx];
                let rest_ns = dp[work / slot_entry.unit][next_def_idx];
                (rest_ns != u64::MAX).then_some((best_ns, rest_ns, has_terminal_catalog))
            }
            SlotCover::Bulk {
                best_total,
                tail_start,
                tail_dp,
            } => {
                let rest_ns = slot_entry.bulk_cover_with_tail_ns(
                    start + work,
                    *tail_start,
                    tail_dp,
                    next_deferred,
                )?;
                Some((*best_total, rest_ns, has_terminal_catalog))
            }
        }
    }
}

/// Per-slot memoization of raw and powered speculative survival curves within one pricing pass.
/// Each cache instance is bound to one `optimistic` mode so optimistic and ordinary curves never mix.
pub(super) struct CurveCache {
    optimistic: bool,
    raw: [Option<Vec<f64>>; REQUEST_LANES],
    powered: HashMap<(u64, usize), Vec<f64>>,
}

impl CurveCache {
    pub(super) fn new(optimistic: bool) -> Self {
        Self {
            optimistic,
            raw: std::array::from_fn(|_| None),
            powered: HashMap::new(),
        }
    }

    pub(super) fn get_or_insert_with(
        &mut self,
        slot: usize,
        alpha: f64,
        optimistic: bool,
        build_raw: impl FnOnce() -> Vec<f64>,
    ) -> &[f64] {
        debug_assert_eq!(
            self.optimistic, optimistic,
            "CurveCache cannot mix optimistic and non-optimistic survival curves"
        );
        if alpha == 1.0 {
            self.raw[slot].get_or_insert_with(build_raw)
        } else {
            let raw_slot = &mut self.raw[slot];
            self.powered
                .entry((alpha.to_bits(), slot))
                .or_insert_with(|| {
                    let raw = raw_slot.get_or_insert_with(build_raw);
                    #[cfg(test)]
                    super::rounds::POWERED_CURVE_EVALUATIONS
                        .set(super::rounds::POWERED_CURVE_EVALUATIONS.get() + 1);
                    raw.iter().map(|&p| p.powf(alpha)).collect()
                })
        }
    }

    #[cfg(test)]
    pub(super) fn is_cached(&self, slot: usize) -> bool {
        self.raw[slot].is_some()
    }
}

#[derive(Clone, Copy)]
pub(super) struct Candidate {
    pub draft_tokens: usize,
    pub kind: GraphKind,
    pub mask: u64,
    pub batch: usize,
    pub capacity: usize,
    pub packed_token_capacity: usize,
    pub prefill_capacity: usize,
    pub prefill_slot: Option<usize>,
    pub work: usize,
    pub duration_ns: u64,
    pub rate: ValueRate,
    pub feedback: bool,
    pub cold_seed_prefill: bool,
    pub host_lengths: Option<[usize; REQUEST_LANES]>,
}

impl Candidate {
    pub(super) fn cost_key(self) -> cost::Key {
        cost::Key { drafts: self.draft_tokens,
            kind: self.kind,
            batch: self.batch,
            tokens: self.capacity,
            prefill: self.prefill_capacity,
            packed: self.packed_token_capacity,
        }
    }
}

impl RequestScheduler {
    #[cfg(test)]
    pub(super) fn dominates_padding(&self, smaller: Candidate, larger: Candidate) -> bool {
        self.dominates_padding_with(&smaller, &larger,
            || self.candidate_round_lengths(&smaller), || self.candidate_round_lengths(&larger))
    }

    fn candidate_round_lengths(&self, candidate: &Candidate) -> [usize; REQUEST_LANES] {
        candidate.host_lengths.unwrap_or_else(||
            self.round_lengths(candidate.mask, candidate.batch, candidate.draft_tokens,
                candidate.capacity, candidate.packed_token_capacity))
    }

    fn dominates_padding_with(&self, smaller: &Candidate, larger: &Candidate,
        short: impl FnOnce() -> [usize; REQUEST_LANES], long: impl FnOnce() -> [usize; REQUEST_LANES]) -> bool {
        let rows = |candidate: &Candidate| {
            if candidate.packed_token_capacity != 0 {
                candidate.packed_token_capacity
            } else if candidate.kind == GraphKind::Mixed {
                candidate.prefill_capacity + (candidate.batch - 1) * candidate.capacity
            } else {
                candidate.batch * candidate.capacity
            }
        };
        let physical = |candidate: &Candidate| [candidate.batch, candidate.capacity,
            candidate.prefill_capacity, rows(candidate), candidate.draft_tokens];
        let left = physical(smaller);
        let right = physical(larger);
        if smaller.kind != larger.kind || smaller.mask != larger.mask
            || smaller.prefill_slot != larger.prefill_slot
            || left == right {
            return false;
        }
        if smaller.kind == GraphKind::Speculative {
            let gpu_smaller = self.gpu_prefix_allocation(
                smaller.batch, smaller.draft_tokens, smaller.capacity, smaller.packed_token_capacity,
            );
            if gpu_smaller
                && smaller.batch < larger.batch
                && smaller.capacity == larger.capacity
                && smaller.draft_tokens == larger.draft_tokens
                && smaller.packed_token_capacity != 0
                && larger.packed_token_capacity != 0
                && self.gpu_prefix_allocation(
                    larger.batch, larger.draft_tokens, larger.capacity, larger.packed_token_capacity,
                )
            {
                let long = long();
                let needed = long.iter().sum::<usize>().min(larger.packed_token_capacity);
                return smaller.packed_token_capacity >= needed;
            }
            if left.iter().zip(right).any(|(a, b)| *a > b) {
                return false;
            }
            let short = short();
            let long = long();
            if gpu_smaller && smaller.packed_token_capacity != larger.packed_token_capacity
                && short.iter().sum::<usize>() > smaller.packed_token_capacity
            {
                return false;
            }
            return short == long;
        }
        if left.iter().zip(right).any(|(a, b)| *a > b) {
            return false;
        }
        if smaller.kind.is_prefill() {
            return smaller.work == larger.work && smaller.host_lengths == larger.host_lengths;
        }
        if smaller.capacity == larger.capacity && smaller.prefill_capacity == larger.prefill_capacity {
            return true;
        }
        bits(smaller.mask).all(|slot| {
            let request = self.slots[slot].request.as_ref().unwrap();
            if smaller.prefill_slot == Some(slot) {
                self.prefill_work(request, smaller.prefill_capacity)
                    == self.prefill_work(request, larger.prefill_capacity)
            } else {
                let kind = if smaller.kind == GraphKind::Mixed {
                    if self.speculative_widths.is_empty() { GraphKind::Decode } else { GraphKind::Speculative }
                } else { smaller.kind };
                self.lane_tokens(request, kind, smaller.capacity)
                    == self.lane_tokens(request, kind, larger.capacity)
            }
        })
    }

    pub(super) fn prune_padding(&self, candidates: &mut [Candidate]) -> usize {
        // In the general pass, only candidates with the same kind, cohort, and prefill row can
        // dominate one another; the second pass adds an explicit cross-cohort exception for
        // GPU-allocated ragged speculative shapes. Domination does not depend on candidate order,
        // and each candidate's round lengths are estimated at most once.
        let dominated = {
            let candidates = &*candidates;
            let group = |index: &usize| {
                let candidate = &candidates[*index];
                (candidate.kind as u8, candidate.mask, candidate.prefill_slot)
            };
            let mut order: Vec<_> = (0..candidates.len()).collect();
            order.sort_unstable_by_key(group);
            let lengths: Vec<std::cell::OnceCell<[usize; REQUEST_LANES]>> =
                candidates.iter().map(|_| Default::default()).collect();
            let length = |index: usize| *lengths[index].get_or_init(|| self.candidate_round_lengths(&candidates[index]));
            let mut dominated = vec![false; candidates.len()];
            for peers in order.chunk_by(|a, b| group(a) == group(b)) {
                for &index in peers {
                    dominated[index] = peers.iter().any(|&other| self.dominates_padding_with(
                        &candidates[other], &candidates[index], || length(other), || length(index)));
                }
            }
            // Reject padded GPU-allocated ragged speculative batch capacities when a strictly
            // tighter surviving prepared batch covers the candidate's active cohort with at least
            // as much usable target token capacity (even when ragged token grids differ across
            // batch buckets). Process in ascending batch order so a dominated intermediate batch
            // can never prune a wider cohort that no surviving tighter batch covers.
            let mut ragged_order: Vec<usize> = (0..candidates.len())
                .filter(|&index| {
                    !dominated[index]
                        && candidates[index].kind == GraphKind::Speculative
                        && candidates[index].packed_token_capacity != 0
                        && self.gpu_prefix_allocation(
                            candidates[index].batch,
                            candidates[index].draft_tokens,
                            candidates[index].capacity,
                            candidates[index].packed_token_capacity,
                        )
                })
                .collect();
            ragged_order.sort_unstable_by_key(|&index| candidates[index].batch);
            for &index in &ragged_order {
                let candidate = &candidates[index];
                let lanes = candidate.mask.count_ones() as usize;
                let needed = length(index).iter().sum::<usize>().min(candidate.packed_token_capacity);
                dominated[index] = ragged_order.iter().any(|&other_idx| {
                    let other = &candidates[other_idx];
                    !dominated[other_idx]
                        && other.batch >= lanes
                        && other.batch < candidate.batch
                        && other.capacity == candidate.capacity
                        && other.draft_tokens == candidate.draft_tokens
                        && other.packed_token_capacity >= needed
                        && (other.mask & candidate.mask) == candidate.mask
                });
            }
            dominated
        };
        let mut retained = 0;
        for (index, dominated) in dominated.into_iter().enumerate() {
            if !dominated {
                candidates.swap(index, retained);
                retained += 1;
            }
        }
        // Keep dominated candidates in the tail for funded cost-refresh probes.
        retained
    }

    pub fn configure_policy(&mut self, policy: PolicyConfig) -> Result<()> {
        if self.submitted != Fence(0) || self.slots.iter().any(Slot::has_live_request) {
            return Err("scheduling policy must be configured before admission".into());
        }
        policy.validate()?;
        self.policy = policy;
        self.costs.advance_to(self.now_ns, self.policy.estimate_ttl_ns);
        Ok(())
    }

    pub fn advance_to(&mut self, now_ns: u64) -> Result<()> {
        if now_ns < self.now_ns {
            return Err("scheduler clock must be monotonic".into());
        }
        self.now_ns = now_ns;
        self.costs.advance_to(now_ns, self.policy.estimate_ttl_ns);
        if let Some(diff) = &mut self.diffusion {
            diff.costs.advance_to(now_ns, diff.policy.estimate_ttl_ns);
        }
        Ok(())
    }

    pub fn set_arrival(
        &mut self,
        handle: RequestHandle,
        arrival_ns: u64,
        readmitted_output_ns: Option<u64>,
    ) -> Result<()> {
        let request = self.request(handle)?;
        if arrival_ns > self.now_ns
            || readmitted_output_ns.is_some_and(|wait_ns| wait_ns > self.now_ns)
            || request.last_use != Fence(0)
        {
            return Err("arrival must precede admission and be assigned before dispatch".into());
        }
        let request = self.slots[handle.slot as usize].request.as_mut().unwrap();
        request.accounting.arrival_ns = arrival_ns;
        request.accounting.last_progress_ns = arrival_ns;
        request.accounting.first_output_wait_ns =
            readmitted_output_ns.map_or(arrival_ns, |wait_ns| wait_ns.max(arrival_ns));
        Ok(())
    }

    pub fn published_output(&mut self, handle: RequestHandle, fence: Fence) -> Result<()> {
        if fence != self.completed {
            return Err("output publication must be reported before the next completion".into());
        }
        if self.request(handle)?.accounting.pending_publication_fence != Some(fence) {
            return Err(
                "output publication must name the request's latest output completion".into(),
            );
        }
        let accounting = &mut self.slots[handle.slot as usize]
            .request
            .as_mut()
            .unwrap()
            .accounting;
        if accounting.last_output_fence != Some(fence) {
            accounting.published_deliveries += 1;
            accounting.last_output_fence = Some(fence);
            accounting.service.publish(fence, self.policy.adaptation_ms);
        }
        accounting.last_output_ns = Some(self.now_ns);
        Ok(())
    }

    pub(super) fn accounting(&self) -> RequestAccounting {
        RequestAccounting {
            arrival_ns: self.now_ns,
            last_progress_ns: self.now_ns,
            first_output_wait_ns: self.now_ns,
            ..Default::default()
        }
    }
    pub(super) fn request_kind(&self, request: &LiveRequest) -> Option<GraphKind> {
        Some(match request.phase {
            RequestPhase::Initialize => GraphKind::Init,
            RequestPhase::Restore => GraphKind::Restore,
            RequestPhase::Vision => GraphKind::Vision,
            RequestPhase::AudioEncode => GraphKind::AudioEncode,
            RequestPhase::Prefill => request.prefill_kind(),
            RequestPhase::Resume => GraphKind::Resume,
            RequestPhase::Decode if self.speculative_widths.is_empty() => GraphKind::Decode,
            RequestPhase::Decode => GraphKind::Speculative,
            RequestPhase::Snapshot => GraphKind::Snapshot,
            _ => return None,
        })
    }

    pub(super) fn eligible(&self, request: &LiveRequest) -> bool {
        let Some(kind) = self.request_kind(request) else {
            return false;
        };
        if request.window_snapshot_ready
            || (request.phase == RequestPhase::Vision && !request.conditioned_inputs_ready)
        {
            return false;
        }
        if request.pending > 0
            && !((request.phase == RequestPhase::Decode
                || (request.phase == RequestPhase::Prefill
                    && !request.prompt_logprobs
                    && request.checkpoint_capture.is_none()
                    && request.scheduled_consumed < request.prefill_limit() as u64
                    && request.scheduled_consumed < request.prompt_tokens as u64))
                && request.pending < 2
                && (!request.grammar_constrained
                    || self.has_async_grammar_graph(request, kind, 1)))
        {
            return false;
        }
        if request.phase == RequestPhase::Decode {
            request.scheduled_consumed < self.limits.max_sequence_tokens as u64
                && request.generated_tokens as usize + self.pending_ceiling(request)
                    < request.max_new_tokens as usize
                && self.fits_next_rounds(request)
        } else {
            true
        }
    }

    fn prefill_catalog(&self, kind: GraphKind) -> &[usize] {
        match kind {
            GraphKind::ScoredPrefill => &self.scored_prefill_catalog,
            GraphKind::TerminalPrefill => &self.terminal_prefill_catalog,
            _ => &self.prefill_catalog,
        }
    }

    /// A trailing message segment shorter than this is absorbed into the
    /// preceding chunk instead of running as its own prefill graph.
    fn prefill_tail_merge_limit(capacity: usize) -> usize {
        (capacity / 16).clamp(64, 512)
    }

    fn prefill_catalog_for_terminal(&self, kind: GraphKind, terminal_only: bool) -> &[usize] {
        self.prefill_catalog(if kind == GraphKind::ScoredPrefill { kind }
            else if terminal_only { GraphKind::TerminalPrefill } else { GraphKind::Prefill })
    }

    pub(super) fn prefill_work(&self, request: &LiveRequest, capacity: usize) -> usize {
        self.prefill_work_through(request, capacity, self.estimated_checkpoint_cut(request))
    }

    pub(super) fn prefill_work_through(&self, request: &LiveRequest, capacity: usize, cut: Option<usize>) -> usize {
        self.prefill_work_from(request, Self::prefill_cursor(request), capacity, cut)
    }

    pub(super) fn prefill_work_from(
        &self,
        request: &LiveRequest,
        start: usize,
        capacity: usize,
        cut: Option<usize>,
    ) -> usize {
        let limit = request.prefill_limit();
        let mut end = cut
            .unwrap_or(request.prompt_tokens)
            .min(start.saturating_add(capacity))
            .min(limit);
        if self.policy.prefill_tail_merge
            && !request.preserve_message_anchor
            && end < request.prompt_tokens
            && request.prompt_tokens <= start.saturating_add(capacity).min(limit)
            && request.prompt_tokens - end <= Self::prefill_tail_merge_limit(capacity)
        {
            end = request.prompt_tokens;
        }
        if let Some(span) = request
            .prefill_spans
            .iter()
            .find(|s| s.start < end && end < s.end)
        {
            end = span.start;
        }
        end.saturating_sub(start)
    }

    /// Single ascending catalog pass returning `(natural_fit, seed)`:
    /// - `natural_fit`: smallest registered capacity achieving maximum single-step
    ///   prefill work through `cut`, preserving smaller-capacity tie-break.
    /// - `seed`: smallest eligible registered capacity and its resolved prefill kind,
    ///   used to seed cold prefill discovery while active age-priced lanes wait.
    fn prefill_discovery_capacities_for_terminal(
        &self,
        request: &LiveRequest,
        catalog: &[usize],
        cut: Option<usize>,
        terminal_only: bool,
    ) -> Option<PrefillDiscoveryFit> {
        let mut best: Option<(usize, usize, (usize, GraphKind))> = None;
        for &capacity in catalog {
            let work = self.prefill_work_through(request, capacity, cut);
            if work == 0 {
                continue;
            }
            let resolved = self.resolve_prefill_kind(request, capacity, work, cut);
            if terminal_only && resolved == GraphKind::Prefill {
                continue;
            }
            if self.costs.duration(resolved, 1, capacity).is_none() {
                continue;
            }
            match best {
                None => best = Some((capacity, work, (capacity, resolved))),
                Some((_, best_work, seed)) if work > best_work => {
                    best = Some((capacity, work, seed));
                }
                Some(_) => {}
            }
        }
        best.map(|(natural_fit, _, seed)| PrefillDiscoveryFit { natural_fit, seed })
    }

    /// Whether `[start, request.prompt_tokens)` fits in a single eligible prefill
    /// graph when no checkpoint cut is imposed.
    pub(super) fn fits_single_prefill_from(&self, request: &LiveRequest, start: usize) -> bool {
        if request.prefill_limit() != request.prompt_tokens || start >= request.prompt_tokens {
            return false;
        }
        let remaining = request.prompt_tokens - start;
        let terminal_only = self.prefill_requires_terminal_completion_from(request, start, None);
        let catalog = self.prefill_catalog(if request.prompt_logprobs {
            GraphKind::ScoredPrefill
        } else if terminal_only {
            GraphKind::TerminalPrefill
        } else {
            GraphKind::Prefill
        });
        catalog.iter().copied().any(|capacity| {
            let work = self.prefill_work_from(request, start, capacity, None);
            if work != remaining {
                return false;
            }
            let resolved = self.resolve_prefill_kind_from(request, start, capacity, work, None);
            !(terminal_only && resolved == GraphKind::Prefill)
                && self.costs.prefill_entry(resolved, capacity).is_some()
        })
    }

    /// Whether a completed prefill chunk should carry `first_output_wait_ns` forward
    /// rather than resetting it on progress.
    ///
    /// Preserves the wait clock in two cases:
    /// (1) an armed interior `RetentionRole::Anchor` cut whose pre-chunk remainder
    /// `[request.consumed_tokens, request.prompt_tokens)` fits in one eligible prefill
    /// graph (carries across the forced split and boundary snapshot; we intentionally
    /// do not require `prefill < step.token_capacity` because an anchor caps larger
    /// capacities to the same work, and when `TerminalPrefill` clears `deferred_prefill`
    /// at an interior anchor, `fits_single_prefill_from` runs against the pre-completion
    /// `deferred_prefill` state so it checks the terminal prefill catalog), and
    /// (2) an age-priced intermediate `Prefill` or `TerminalPrefill` chunk without a
    /// checkpoint capture under an active age-priced stream (`decode_age_price > 0.0`)
    /// whose full uncached prompt `[request.admission_reused_tokens, request.prompt_tokens)`
    /// fit in one eligible prefill graph, including subsequent chunks while
    /// `deferred_prefill` is set or reconciled before an interior anchor. Multi-chunk prompts exceeding max capacity at admission keep resetting on
    /// chunk progress so their tail cannot jump to a large `TerminalPrefill`.
    pub(super) fn preserves_first_output_wait(
        &self,
        kind: GraphKind,
        request: &LiveRequest,
        record: &CompletionRecord,
        finished: bool,
        prefill: u64,
        output: u32,
    ) -> bool {
        let base_ok = kind.is_prefill()
            && record.status != 3
            && !finished
            && prefill > 0
            && output == 0
            && (record.consumed_tokens as usize) < request.prompt_tokens;
        let anchor_split = !(request.deferred_prefill && kind != GraphKind::TerminalPrefill)
            && request.checkpoint_capture.is_some_and(|capture| {
                capture.role == RetentionRole::Anchor
                    && capture.endpoint == record.consumed_tokens as u64
            })
            && self.fits_single_prefill_from(request, request.consumed_tokens as usize);
        let age_priced_chunk = request.checkpoint_capture.is_none()
            && matches!(kind, GraphKind::Prefill | GraphKind::TerminalPrefill)
            && self.policy.decode_age_price > 0.0
            && self.has_active_age_priced_stream()
            && self.fits_single_prefill_from(request, request.admission_reused_tokens as usize);
        base_ok && (anchor_split || age_priced_chunk)
    }

    fn prefill_slot_state(&self, plan: &mut PrefillSlotPlan, request: &LiveRequest, age_price: f64) -> (Option<usize>, bool) {
        if !plan.ready {
            plan.cut = self.estimated_checkpoint_cut(request);
            plan.terminal_only = self.prefill_requires_terminal_completion_for_age(request, plan.cut, age_price);
            plan.ready = true;
        }
        (plan.cut, plan.terminal_only)
    }

    #[allow(clippy::too_many_arguments)]
    fn prefill_candidate_ns(
        &self, plan: &mut PrefillSlotPlan, request: &LiveRequest, kind: GraphKind, capacity: usize,
        work: usize, age_price: f64, predictor: Option<cost::PrefillPredictor>,
        discovery: cost::PrefillDiscoveryAvailability,
        last_interp: &mut Option<(usize, u64, Option<u64>)>,
    ) -> Option<(u64, bool)> {
        if let Some(p) = predictor {
            return Some((p.predict(work, request.scheduled_consumed), false));
        }
        let fit = *plan.fit.get_or_insert_with(|| {
            let catalog = self.prefill_catalog_for_terminal(
                kind,
                plan.terminal_only || request.deferred_prefill,
            );
            self.prefill_discovery_capacities_for_terminal(
                request, catalog, plan.cut, plan.terminal_only,
            )
        });
        let fit = fit?;
        if age_price > 0.0 {
            if discovery.has_measured_decode && !discovery.has_measured_prefill_peer(kind) {
                if discovery.yield_backed_off_cold_seed && discovery.cold_seed_backed_off(kind) {
                    return None;
                }
                if !discovery.cold_seed_exhausted(kind) {
                    return (fit.seed == (capacity, kind)).then_some((0, true));
                }
            }
            if capacity <= fit.natural_fit {
                let interp = match *last_interp {
                    Some((w, pos, res)) if w == work && pos == request.scheduled_consumed => res,
                    _ => {
                        let res = self.costs.interpolated_prefill_duration(kind, capacity, work, request.scheduled_consumed);
                        *last_interp = Some((work, request.scheduled_consumed, res));
                        res
                    }
                };
                if let Some(ns) = interp { return Some((ns, false)); }
            }
        }
        (fit.natural_fit == capacity).then_some((0, false))
    }

    fn is_unmeasured_candidate(&self, candidate: Candidate) -> bool {
        let key = candidate.cost_key();
        let duration = if candidate.kind == GraphKind::Speculative {
            self.costs
                .duration_for_spec_bin(key, self.active_spec_bin_for_mask(candidate.mask))
        } else {
            self.costs.duration_key(key)
        };
        candidate.rate.duration_ns == 0 || duration.unwrap_or(0) == 0
    }

    pub fn submission_window_available(&self, duration_ns: u64) -> bool {
        self.submissions.len() < 2
            && !self.submissions.values().any(|s| s.blocks_following)
            && (self.submissions.is_empty() || duration_ns > 0)
            && self.window_remaining().is_some()
    }

    pub(super) fn window_remaining(&self) -> Option<u64> {
        let Some((_, first)) = self.submissions.first_key_value() else {
            return Some(0);
        };
        if self.now_ns >= first.expected_finish_ns {
            return None;
        }
        Some(
            self.submissions
                .last_key_value()
                .unwrap()
                .1
                .expected_finish_ns
                .saturating_sub(self.now_ns),
        )
    }

    /// Unscaled per-prefill-token coalescing continuation value (in log form)
    /// pricing the steady-state decode-batch efficiency gain (`K -> K + m`)
    /// unlocked over a bounded output horizon when queued prefills join an
    /// under-batched active decode cohort.
    pub(super) fn coalescing_prefill_log_bonus(&self, curves: &mut CurveCache) -> [f64; REQUEST_LANES] {
        let mut bonus_log = [f64::NEG_INFINITY; REQUEST_LANES];
        if self.policy.coalescing_horizon_tokens <= 0.0 {
            return bonus_log;
        }
        let mut decoder_slots = [0usize; REQUEST_LANES];
        let mut decoder_rems = [0usize; REQUEST_LANES];
        let mut decoder_count = 0usize;
        let mut prefillers = [(0usize, 0usize, 0usize); REQUEST_LANES];
        let mut prefiller_count = 0usize;
        for (slot, entry) in self.slots.iter().enumerate() {
            let Some(r) = entry
                .request
                .as_ref()
                .filter(|r| !terminal_cleanup(r) && self.request_kind(r).is_some())
            else {
                continue;
            };
            if r.consumed_tokens >= r.prompt_tokens as u64 {
                if r.generated_tokens > 0
                    && r.generated_tokens < r.max_new_tokens
                    && r.scheduled_consumed < self.limits.max_sequence_tokens as u64
                {
                    let rem = ((r.max_new_tokens - r.generated_tokens) as usize)
                        .min(self.limits.max_sequence_tokens.saturating_sub(r.scheduled_consumed as usize));
                    if rem > 0 {
                        decoder_slots[decoder_count] = slot;
                        decoder_rems[decoder_count] = rem;
                        decoder_count += 1;
                    }
                }
            } else if !r.prompt_logprobs && r.scheduled_consumed < r.prompt_tokens as u64 {
                let initial_prefill = r.initial_prefill_tokens();
                let remaining = r.prompt_tokens.saturating_sub(r.scheduled_consumed as usize);
                let amortize = if remaining < initial_prefill && r.prefill_limit() == r.prompt_tokens {
                    let terminal_only =
                        self.prefill_must_complete_terminally_from(r, r.scheduled_consumed as usize, None);
                    let pure_min = self
                        .prefill_catalog_for_terminal(r.prefill_kind(), terminal_only)
                        .first()
                        .copied();
                    let mixed_min = (!r.deferred_prefill)
                        .then(|| self.mixed_catalog.iter().map(|&(_, _, p)| p).min())
                        .flatten();
                    let min_cap = pure_min.into_iter().chain(mixed_min).min().unwrap_or(0);
                    if remaining <= min_cap
                        && self
                            .estimated_checkpoint_cut(r)
                            .is_none_or(|cut| cut >= r.prompt_tokens)
                    {
                        remaining
                    } else {
                        initial_prefill
                    }
                } else {
                    initial_prefill
                };
                let post_prefill = (r.max_new_tokens as usize)
                    .min(self.limits.max_sequence_tokens.saturating_sub(r.prompt_tokens))
                    .saturating_sub(1);
                if post_prefill > 0 {
                    prefillers[prefiller_count] = (slot, amortize, post_prefill);
                    prefiller_count += 1;
                }
            }
        }
        if decoder_count == 0 || prefiller_count == 0 {
            return bonus_log;
        }
        let max_drafts = self.capabilities.completion_token_capacity.saturating_sub(1);
        let mut mean_prefixes: Vec<(u64, Vec<f64>)> = Vec::new();
        if !self.speculative_widths.is_empty() && max_drafts > 0 {
            let mut distinct_alphas: Vec<f64> =
                Vec::with_capacity(1 + self.policy.adaptive_verification_alpha_by_batch.len());
            distinct_alphas.push(self.policy.adaptive_verification_alpha);
            for &(_, alpha) in &self.policy.adaptive_verification_alpha_by_batch {
                if !distinct_alphas.iter().any(|a| a.to_bits() == alpha.to_bits()) {
                    distinct_alphas.push(alpha);
                }
            }
            mean_prefixes.reserve(distinct_alphas.len());
            let inv_d = 1.0 / decoder_count as f64;
            for alpha in distinct_alphas {
                let mut prefix = vec![0.0; max_drafts + 1];
                for &slot in &decoder_slots[..decoder_count] {
                    let r = self.slots[slot].request.as_ref().unwrap();
                    let curve = curves.get_or_insert_with(slot, alpha, false, || {
                        self.speculative_curve(r, false)
                    });
                    let bound = curve.len().min(max_drafts);
                    for (dst, &p) in prefix[1..=bound].iter_mut().zip(&curve[..bound]) {
                        *dst += p;
                    }
                }
                let mut acc = 1.0;
                prefix[0] = acc;
                for entry in &mut prefix[1..] {
                    acc += *entry * inv_d;
                    *entry = acc;
                }
                mean_prefixes.push((alpha.to_bits(), prefix));
            }
        }
        let expected_at = |batch: usize, eff_width: f64| -> f64 {
            if eff_width <= 1.0 || mean_prefixes.is_empty() {
                return 1.0;
            }
            let alpha_bits = self.policy.alpha_for_batch(batch).to_bits();
            let prefix = mean_prefixes
                .iter()
                .find(|(bits, _)| *bits == alpha_bits)
                .map_or(&mean_prefixes[0].1, |(_, p)| p);
            let drafts = eff_width - 1.0;
            let full = (drafts.floor() as usize).min(max_drafts);
            let frac = (drafts - full as f64).clamp(0.0, 1.0);
            if full < max_drafts && frac > 0.0 {
                prefix[full] + frac * (prefix[full + 1] - prefix[full])
            } else {
                prefix[full]
            }
        };
        let best_decode_rate = |n_streams: usize| -> f64 {
            let mut best = 0.0f64;
            if self.speculative_widths.is_empty() {
                for &batch in self.costs.batches(GraphKind::Decode) {
                    if let Some(ns) = self.costs.duration(GraphKind::Decode, batch, 1).filter(|&n| n > 0) {
                        let served = n_streams.min(batch) as f64;
                        let ms = ns as f64 / 1e6;
                        best = best.max(served / ms);
                    }
                }
            } else {
                let spec_bin = self.active_decode_spec_bin();
                let mut saw_packed = false;
                for shape in self.costs.packed_round_shapes_for_bin(spec_bin) {
                    saw_packed = true;
                    if shape.nanos == 0
                        || shape.batch > self.limits.request_slots
                        || !self.speculative_widths_for(shape.batch).contains(&shape.width)
                    {
                        continue;
                    }
                    let served = n_streams.min(shape.batch);
                    let max_per_lane = (shape.drafts + 1).min(shape.width) as f64;
                    let packed_per_lane = if shape.tokens > 0 {
                        shape.tokens as f64 / served as f64
                    } else {
                        max_per_lane
                    };
                    let eff_width = max_per_lane.min(packed_per_lane).max(1.0);
                    let per_lane = expected_at(shape.batch, eff_width);
                    let mean_out = decoder_rems[..decoder_count]
                        .iter()
                        .map(|&rem| per_lane.min(rem as f64).max(1.0))
                        .sum::<f64>()
                        / decoder_count as f64;
                    let ms = shape.nanos as f64 / 1e6;
                    best = best.max(served as f64 * mean_out / ms);
                }
                if !saw_packed {
                    for &(batch, ref widths) in &self.speculative_catalog {
                        for &width in widths {
                            if let Some(ns) = self
                                .costs
                                .speculative_duration_for_bin(spec_bin, batch, width)
                                .filter(|&n| n > 0)
                            {
                                let served = n_streams.min(batch);
                                let per_lane = expected_at(batch, width as f64);
                                let mean_out = decoder_rems[..decoder_count]
                                    .iter()
                                    .map(|&rem| per_lane.min(rem as f64).max(1.0))
                                    .sum::<f64>()
                                    / decoder_count as f64;
                                let ms = ns as f64 / 1e6;
                                best = best.max(served as f64 * mean_out / ms);
                            }
                        }
                    }
                }
            }
            best
        };
        let base_rate = best_decode_rate(decoder_count);
        if base_rate <= 0.0 {
            return bonus_log;
        }
        let mut best_surplus_per_horizon = 0.0f64;
        for added in 1..=prefiller_count {
            let next_rate = best_decode_rate(decoder_count + added);
            if next_rate > base_rate {
                let total = (decoder_count + added) as f64;
                let multiplier = (total / added as f64) * (1.0 - base_rate / next_rate);
                // Value the unlocked batch-efficiency throughput surplus at intrinsic
                // `output_token_value` so coalescing never amplifies low-rate fairness
                // prices into starving active decoders during long prefills.
                best_surplus_per_horizon =
                    best_surplus_per_horizon.max(self.policy.output_token_value * multiplier);
            }
        }
        if best_surplus_per_horizon <= 0.0 {
            return bonus_log;
        }
        for &(slot, initial_prefill, post_prefill) in &prefillers[..prefiller_count] {
            let ph = self.policy.coalescing_horizon_tokens.min(post_prefill as f64);
            let horizon = decoder_rems[..decoder_count]
                .iter()
                .map(|&rem| (rem as f64).min(ph))
                .sum::<f64>()
                / decoder_count as f64;
            if horizon > 0.0 {
                // Amortize the unlocked coalescing surplus uniformly across the prefiller's
                // uncached prompt tokens so total credit sums to 1x regardless of chunking
                // and chunk sizing stays smooth under active decode waiting age.
                let per_token = (best_surplus_per_horizon * horizon) / initial_prefill as f64;
                if per_token.is_finite() && per_token > 0.0 {
                    bonus_log[slot] = per_token.ln();
                }
            }
        }
        bonus_log
    }

    pub(super) fn lane_values(&self, window_ns: u64) -> ([LaneValue; REQUEST_LANES], f64, f64) {
        let mut curves = CurveCache::new(false);
        self.lane_values_with_curves(window_ns, &mut curves)
    }

    fn lane_values_with_curves(
        &self,
        window_ns: u64,
        curves: &mut CurveCache,
    ) -> ([LaneValue; REQUEST_LANES], f64, f64) {
        let mut values = [LaneValue::default(); REQUEST_LANES];
        let count = self
            .slots
            .iter()
            .filter(|s| {
                s.request
                    .as_ref()
                    .is_some_and(|r| self.request_kind(r).is_some())
                    || s.diffusion.is_some()
            })
            .count()
            .max(1);
        let mut token_log = [f64::NEG_INFINITY; REQUEST_LANES];
        let mut delivery_log = token_log;
        let coalesce_log = self.coalescing_prefill_log_bonus(curves);
        let rates: [_; REQUEST_LANES] = std::array::from_fn(|slot| {
            self.slots
                .get(slot)
                .and_then(|s| s.request.as_ref())
                .filter(|r| self.request_kind(r).is_some())
                .map(|r| self.service_rates(r))
                .unwrap_or_default()
        });
        let (references, incumbent_decode_batch_ms) =
            self.delivery_references_and_decode_batch(&rates.map(|(_, d)| d));
        let mut scale = 0.0f64
            .max(self.policy.output_token_value.ln())
            .max(self.policy.decode_age_price.ln())
            .max(self.policy.terminal_value.ln())
            .max(self.policy.terminal_age_price.ln());
        for (slot, entry) in self.slots.iter().enumerate() {
            let Some(r) = entry
                .request
                .as_ref()
                .filter(|r| self.request_kind(r).is_some())
            else {
                continue;
            };
            let (tokens, deliveries) = rates[slot];
            if terminal_cleanup(r) {
                values[slot].terminal = self.policy.terminal_value;
                values[slot].age_ms = self.now_ns.saturating_add(window_ns).saturating_sub(
                    r.accounting.terminal_since_ns.expect("terminal retirement has a start time"),
                ) as f64 / 1e6;
                if !r.prefill_only && let Some(reference) = references[slot] {
                    values[slot].reference_delivery_ms = reference.excluded_wait_ms;
                    values[slot].age_price = self.policy.terminal_age_price;
                }
                continue;
            }
            let service = self.projected_service(r);
            if let Some(rate) = tokens {
                let mut price = service
                    .tokens
                    .unwrap_or_else(|| ServicePrice::initial(rate / count as f64));
                if let Some(previous) = service.prefill_rate {
                    if r.consumed_tokens < r.prompt_tokens as u64 {
                        price.rebase(previous, rate);
                    } else {
                        price.rebase_upward(previous, rate);
                    }
                }
                token_log[slot] = price.log_price(self.policy.token_fairness);
            }
            if !r.prefill_only && let Some(reference) = references[slot].filter(|_| deliveries.is_some()) {
                delivery_log[slot] = service
                    .deliveries
                    .unwrap_or_else(|| ServicePrice::initial(reference.served_share))
                    .log_price(self.policy.delivery_fairness);
                values[slot].reference_delivery_ms = reference.excluded_wait_ms;
                values[slot].age_price = self.policy.decode_age_price;
                let last_delivery = self
                    .submissions
                    .values()
                    .filter(|submission| {
                        submission.as_text().is_some_and(|sub| {
                            matches!(sub.kind, GraphKind::Decode | GraphKind::Speculative)
                                && sub.lanes.iter().any(|lane| lane.request == r.handle)
                        })
                    })
                    .map(|submission| submission.expected_finish_ns)
                    .max()
                    .unwrap_or_else(|| {
                        r.accounting
                            .last_output_ns
                            .unwrap_or(r.accounting.last_progress_ns)
                    });
                values[slot].age_ms = self.now_ns.saturating_add(window_ns)
                    .saturating_sub(last_delivery) as f64 / 1e6;
            } else if r.consumed_tokens < r.prompt_tokens as u64
                && r.max_new_tokens > 0
                && self.policy.decode_age_price > 0.0
                && self.policy.ttft_target_ms == 0.0
                && incumbent_decode_batch_ms > 0.0
            {
                // First-output waiting-age credit applies under `balanced`
                // (`ttft_target_ms == 0.0`); `interactive` (`ttft_target_ms > 0.0`)
                // retains its explicit TTFT guard and `ttft_decode_interleave` pacing.
                let wait_start = self
                    .submissions
                    .values()
                    .filter(|submission| {
                        submission.as_text().is_some_and(|sub| {
                            sub.lanes.iter().enumerate().any(|(row, lane)| {
                                lane.request == r.handle && sub.lane_kind(row).is_prefill()
                            })
                        })
                    })
                    .map(|submission| submission.expected_finish_ns)
                    .max()
                    .unwrap_or(r.accounting.first_output_wait_ns);
                let age_ms = self
                    .now_ns
                    .saturating_add(window_ns)
                    .saturating_sub(wait_start) as f64
                    / 1e6;
                values[slot].first_output_value = if age_ms > 0.0 {
                    incumbent_decode_batch_ms * age_ms
                } else {
                    0.0
                };
            }
            scale = scale
                .max(token_log[slot])
                .max(delivery_log[slot])
                .max(coalesce_log[slot]);
        }
        let unit = (-scale).exp();
        let scaled_decode_age_price = self.policy.decode_age_price * unit;
        let mut age_price = 0.0;
        for (slot, value) in values.iter_mut().enumerate() {
            value.prefill_token =
                unit + (token_log[slot] - scale).exp() + (coalesce_log[slot] - scale).exp();
            value.output_token =
                self.policy.output_token_value * unit + (token_log[slot] - scale).exp();
            value.delivery = (delivery_log[slot] - scale).exp();
            value.terminal *= unit;
            value.age_price *= unit;
            if value.first_output_value > 0.0 {
                value.first_output_value *= scaled_decode_age_price;
            }
            age_price += value.age_price;
        }
        (values, age_price, scale)
    }

    fn next_progress(
        &self,
        r: &LiveRequest,
        value: LaneValue,
        curves: &mut CurveCache,
    ) -> Option<(u64, f64)> {
        let mut best: Option<(ValueRate, f64)> = None;
        let mut consider = |ns, work| {
            let rate = ValueRate::new(ns, work, 0.0);
            if best.is_none_or(|(old, _)| rate.compare(old).is_gt()) {
                best = Some((rate, work));
            }
        };
        if r.consumed_tokens < r.prompt_tokens as u64 {
            let cut = self.estimated_checkpoint_cut(r);
            let terminal_only = self.prefill_requires_terminal_completion(r, cut);
            let catalog = self.prefill_catalog_for_terminal(r.prefill_kind(), terminal_only);
            let mut natural_fit = None;
            for &capacity in catalog {
                let work = self.prefill_work_through(r, capacity, cut);
                if work == 0 {
                    continue;
                }
                let kind = self.resolve_prefill_kind(r, capacity, work, cut);
                if terminal_only && kind == GraphKind::Prefill {
                    continue;
                }
                if let Some(ns) = self.costs.prefill_duration(kind, capacity, work, r.scheduled_consumed) {
                    if ns == 0
                        && *natural_fit.get_or_insert_with(|| {
                            self.prefill_discovery_capacities_for_terminal(
                                r,
                                catalog,
                                cut,
                                terminal_only,
                            )
                            .map(|fit| fit.natural_fit)
                        }) != Some(capacity)
                    {
                        continue;
                    }
                    consider(
                        ns,
                        value.prefill_within(
                            work,
                            r.initial_prefill_tokens(),
                            r.prefill_emits_token(r.scheduled_consumed as usize + work),
                        ),
                    );
                }
            }
        } else {
            if r.generated_tokens == 0 || self.speculative_widths.is_empty() {
                let kind = if r.generated_tokens == 0 {
                    GraphKind::Resume
                } else {
                    GraphKind::Decode
                };
                for &batch in self.costs.batches(kind) {
                    if let Some(ns) = self.costs.duration(kind, batch, 1) {
                        consider(ns, value.decode(1.0, ns as f64 / 1e6));
                    }
                }
            } else {
                for &(batch, ref widths) in &self.speculative_catalog {
                    for &width in widths {
                        if let Some(ns) = self.speculative_duration(r, batch, width) {
                            let expected = self.cached_expected_tokens(
                                r,
                                batch,
                                self.speculative_tokens(r, width),
                                false,
                                curves,
                            );
                            consider(ns, value.decode(expected, ns as f64 / 1e6));
                        }
                    }
                }
            }
        }
        for &(batch, width, prefill) in &self.mixed_catalog {
            let Some(predictor) = self.costs.mixed_entry(batch, width, prefill) else {
                continue;
            };
            if !self.mixed_allows_request(r, batch, width, prefill) {
                continue;
            }
            if r.consumed_tokens < r.prompt_tokens as u64
                && !r.prompt_logprobs
                && !r.deferred_prefill
            {
                let cut = self.estimated_checkpoint_cut(r);
                if self.prefill_requires_terminal_completion(r, cut) {
                    continue;
                }
                let work = self.prefill_work_through(r, prefill, cut);
                if work > 0 {
                    let ns = predictor.map_or(0, |p| p.predict(work, r.scheduled_consumed));
                    consider(
                        ns,
                        value.prefill_within(
                            work,
                            r.initial_prefill_tokens(),
                            r.prefill_emits_token(r.scheduled_consumed as usize + work),
                        ),
                    );
                }
            } else if r.consumed_tokens >= r.prompt_tokens as u64 && r.generated_tokens > 0 {
                let ns = predictor.map_or(0, |p| p.predict(0, 0));
                let expected = if self.speculative_widths.is_empty() {
                    1.0
                } else {
                    self.cached_expected_tokens(
                        r,
                        batch,
                        self.speculative_tokens(r, width),
                        false,
                        curves,
                    )
                };
                consider(ns, value.decode(expected, ns as f64 / 1e6));
            }
        }
        best.map(|(rate, value)| (rate.duration_ns, value))
    }

    fn prerequisite_value(
        &self,
        r: &LiveRequest,
        kind: GraphKind,
        duration_ns: u64,
        value: LaneValue,
        curves: &mut CurveCache,
    ) -> f64 {
        if terminal_cleanup(r) {
            let ms = duration_ns as f64 / 1e6;
            return value.finish(ms, ms);
        }
        let Some((mut following, work)) = self.next_progress(r, value, curves) else {
            return 0.0;
        };
        if duration_ns == 0 || following == 0 {
            return work;
        }
        let next_window = r.following_conditioned_window();
        if next_window.is_some() {
            let restore = self
                .costs
                .batches(GraphKind::Restore)
                .iter()
                .copied()
                .filter_map(|batch| self.costs.duration(GraphKind::Restore, batch, 1))
                .min()
                .unwrap_or(0);
            if restore == 0 {
                return work;
            }
            following = following.saturating_add(restore);
        }
        let patches = next_window.map_or(&r.vision_patches, |window| &window.patches);
        let skip = usize::from(kind == GraphKind::Vision);
        for patches in patches.iter().skip(skip) {
            let cost = self
                .capabilities
                .vision
                .patch_capacities
                .iter()
                .filter(|n| *n >= patches)
                .filter_map(|n| self.costs.duration(GraphKind::Vision, 1, *n))
                .min()
                .unwrap_or(0);
            if cost == 0 {
                return work;
            }
            following = following.saturating_add(cost);
        }
        work * duration_ns as f64 / duration_ns.saturating_add(following) as f64
    }

    pub(super) fn following_kind(&self, r: &LiveRequest, kind: GraphKind) -> Option<GraphKind> {
        let phase = match kind {
            GraphKind::Snapshot => r.boundary_capture?.resume,
            GraphKind::Init | GraphKind::Restore | GraphKind::Vision | GraphKind::AudioEncode => {
                if r.vision_patches.len() > usize::from(kind == GraphKind::Vision) {
                    return None;
                }
                if r.audio_encode_pending && kind != GraphKind::AudioEncode {
                    return None;
                }
                if r.consumed_tokens == r.prompt_tokens as u64 {
                    RequestPhase::Resume
                } else {
                    RequestPhase::Prefill
                }
            }
            _ => return None,
        };
        match phase {
            RequestPhase::Prefill => Some(r.prefill_kind()),
            RequestPhase::Resume => Some(GraphKind::Resume),
            RequestPhase::Decode if self.speculative_widths.is_empty() => Some(GraphKind::Decode),
            RequestPhase::Decode => Some(GraphKind::Speculative),
            _ => None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn continuation_candidate(
        &self,
        kind: GraphKind,
        capacity: usize,
        duration_ns: u64,
        first_offers: &[(usize, f64)],
        values: &[LaneValue; REQUEST_LANES],
        age_price: f64,
        discovery: cost::PrefillDiscoveryAvailability,
        curves: &mut CurveCache,
    ) -> Option<(u64, ValueRate)> {
        if !matches!(
            kind,
            GraphKind::Init
                | GraphKind::Restore
                | GraphKind::Snapshot
                | GraphKind::Vision
                | GraphKind::AudioEncode
        ) {
            return None;
        }
        let mut prefill_plans = [PrefillSlotPlan::default(); REQUEST_LANES];
        let mut min_solo_ordinary_seed: Option<usize> = None;
        let mask = first_offers
            .iter()
            .fold(0, |mask, (slot, _)| mask | (1 << slot));
        let fill = |selected: u64| {
            let count = selected.count_ones() as usize;
            if count == capacity {
                return selected;
            }
            let mut remaining = [(0, 0.0); REQUEST_LANES];
            let mut n = 0;
            for &offer in first_offers {
                if selected & (1 << offer.0) == 0 {
                    remaining[n] = offer;
                    n += 1;
                }
            }
            selected | best_cohort::<REQUEST_LANES>(&remaining[..n], capacity - count)
        };
        let mut best: Option<(u64, ValueRate)> = None;
        let mut consider = |following: GraphKind, batch, width, prefill| {
            if following.is_prefill() {
                let Some(predictor) = self.costs.prefill_entry(following, width) else {
                    return;
                };
                let first_ms = duration_ns as f64 / 1e6;
                let mut last_interp: Option<(usize, u64, Option<u64>)> = None;
                for slot in bits(mask) {
                    let request = self.slots[slot].request.as_ref().unwrap();
                    if terminal_cleanup(request) {
                        continue;
                    }
                    let Some(promoted_kind) = self.following_kind(request, kind) else {
                        continue;
                    };
                    let matches_kind = if following == GraphKind::TerminalPrefill {
                        promoted_kind == GraphKind::Prefill
                    } else {
                        promoted_kind == following
                    };
                    if !matches_kind {
                        continue;
                    }
                    let (cut, terminal_only) = self.prefill_slot_state(&mut prefill_plans[slot], request, age_price);
                    if following == GraphKind::Prefill && terminal_only { continue; }
                    let work = self.prefill_work_through(request, width, cut);
                    if work == 0 || (matches!(following, GraphKind::Prefill | GraphKind::TerminalPrefill)
                        && self.resolve_prefill_kind(request, width, work, cut) != following)
                    {
                        continue;
                    }
                    let Some((ns, cold_seed)) = self.prefill_candidate_ns(
                        &mut prefill_plans[slot], request, following, width, work, age_price, predictor, discovery, &mut last_interp,
                    ) else {
                        continue;
                    };
                    if cold_seed
                        && matches!(following, GraphKind::Prefill | GraphKind::TerminalPrefill)
                    {
                        min_solo_ordinary_seed =
                            Some(min_solo_ordinary_seed.map_or(width, |m| m.min(width)));
                    }
                    let horizon = if ns == 0 || duration_ns == 0 {
                        0
                    } else {
                        ns.saturating_add(duration_ns)
                    };
                    let total_ms = horizon as f64 / 1e6;
                    let mut value =
                        self.prefill_lane_value(request, following, work, values[slot]);
                    let mut selected = 1u64 << slot;
                    self.fill_finishing_lanes(
                        mask,
                        &mut selected,
                        &mut value,
                        capacity.saturating_sub(1),
                        first_ms,
                        total_ms,
                        values,
                    );
                    let rate = ValueRate::new(horizon, value, age_price);
                    if best.is_none_or(|(_, old)| rate.compare(old).is_gt()) {
                        best = Some((fill(selected), rate));
                    }
                }
                return;
            }
            let mixed_predictor = if following == GraphKind::Mixed {
                let Some(predictor) = self.costs.mixed_entry(batch, width, prefill) else {
                    return;
                };
                predictor
            } else {
                None
            };
            if following == GraphKind::Mixed
                && let Some(pred) = mixed_predictor
                && !pred.is_constant()
            {
                let first_ms = duration_ns as f64 / 1e6;
                let decode = if self.speculative_widths.is_empty() {
                    GraphKind::Decode
                } else {
                    GraphKind::Speculative
                };
                let mut prompt_offers = [(0usize, 0usize, 0u64, false); REQUEST_LANES];
                let mut prompt_count = 0usize;
                for (slot, entry) in self.slots.iter().enumerate() {
                    let Some(request) = entry.request.as_ref() else {
                        continue;
                    };
                    if !self.mixed_allows_request(request, batch, width, prefill) {
                        continue;
                    }
                    let offered = mask & (1 << slot) != 0;
                    if offered && terminal_cleanup(request) {
                        continue;
                    }
                    let promoted_kind = offered
                        .then(|| self.following_kind(request, kind))
                        .flatten();
                    let ready_kind = self
                        .eligible(request)
                        .then(|| self.request_kind(request))
                        .flatten();
                    let promoted = if promoted_kind == Some(GraphKind::Prefill)
                        && !request.deferred_prefill
                    {
                        true
                    } else if ready_kind == Some(GraphKind::Prefill) && !request.deferred_prefill {
                        false
                    } else {
                        continue;
                    };
                    let cut = self.estimated_checkpoint_cut(request);
                    let work = self.prefill_work_through(request, prefill, cut);
                    if work == 0 {
                        continue;
                    }
                    prompt_offers[prompt_count] =
                        (slot, work, request.scheduled_consumed, promoted);
                    prompt_count += 1;
                }
                let mut eval_mixed = |ns: u64, prompt: Option<(usize, usize, bool)>| {
                    let horizon = if ns == 0 || duration_ns == 0 {
                        0
                    } else {
                        ns.saturating_add(duration_ns)
                    };
                    let total_ms = horizon as f64 / 1e6;
                    let preceding = if horizon == 0 { 0 } else { duration_ns };
                    let mut preparing = [(0usize, 0.0); REQUEST_LANES];
                    let mut ready = preparing;
                    let mut finishing = preparing;
                    let (mut p, mut r, mut f) = (0, 0, 0);
                    for (slot, entry) in self.slots.iter().enumerate() {
                        let Some(request) = entry.request.as_ref() else {
                            continue;
                        };
                        let offered = mask & (1 << slot) != 0;
                        if offered && terminal_cleanup(request) {
                            finishing[f] = (slot, values[slot].finish(first_ms, total_ms));
                            f += 1;
                            continue;
                        }
                        if !self.mixed_allows_request(request, batch, width, prefill) {
                            continue;
                        }
                        let promoted_kind = offered
                            .then(|| self.following_kind(request, kind))
                            .flatten();
                        let ready_kind = self
                            .eligible(request)
                            .then(|| self.request_kind(request))
                            .flatten();
                        let promoted = if promoted_kind == Some(decode) {
                            true
                        } else if ready_kind == Some(decode) {
                            false
                        } else {
                            continue;
                        };
                        let offer = (
                            slot,
                            self.cached_lane_value_within(
                                request,
                                decode,
                                batch,
                                width,
                                preceding,
                                horizon,
                                values[slot],
                                curves,
                            ),
                        );
                        if promoted {
                            preparing[p] = offer;
                            p += 1;
                        } else {
                            ready[r] = offer;
                            r += 1;
                        }
                    }
                    let preparing_prompt = usize::from(prompt.is_some_and(|(_, _, pr)| pr));
                    let Some((mut selected, _, mut value)) =
                        best_two_stage_cohort::<REQUEST_LANES>(
                            &preparing[..p],
                            &ready[..r],
                            &finishing[..f],
                            capacity - preparing_prompt,
                            batch - usize::from(prompt.is_some()),
                            1 - preparing_prompt,
                        )
                    else {
                        return;
                    };
                    if let Some((slot, work, promoted)) = prompt {
                        let request = self.slots[slot].request.as_ref().unwrap();
                        value += self.cached_lane_value_for_tokens_within(
                            request,
                            GraphKind::Prefill,
                            batch,
                            work,
                            preceding,
                            horizon,
                            values[slot],
                            curves,
                        );
                        if promoted {
                            selected |= 1 << slot;
                        }
                    }
                    let rate = ValueRate::new(horizon, value, age_price);
                    if best.is_none_or(|(_, old)| rate.compare(old).is_gt()) {
                        best = Some((fill(selected), rate));
                    }
                };
                eval_mixed(pred.predict(0, 0), None);
                for &(slot, work, start_pos, promoted) in &prompt_offers[..prompt_count] {
                    eval_mixed(pred.predict(work, start_pos), Some((slot, work, promoted)));
                }
                return;
            }
            let ns = if following == GraphKind::Speculative {
                // The full B x W graph is already included in the packed round aggregate.
                self.costs
                    .packed_round_duration_for_bin(self.active_decode_spec_bin(), batch, width)
            } else if following == GraphKind::Mixed {
                Some(mixed_predictor.map_or(0, |p| p.predict(0, 0)))
            } else {
                self.costs.shape_duration(following, batch, width, prefill)
            };
            let Some(ns) = ns else {
                return;
            };
            let horizon = if ns == 0 || duration_ns == 0 {
                0
            } else {
                ns.saturating_add(duration_ns)
            };
            let total_ms = horizon as f64 / 1e6;
            let first_ms = duration_ns as f64 / 1e6;
            let mut preparing = [(0, 0.0); REQUEST_LANES];
            let mut ready = preparing;
            let mut finishing = preparing;
            let mut prompts: [Option<(usize, f64)>; 2] = [None, None];
            let (mut p, mut r, mut f) = (0, 0, 0);
            let mixed = following == GraphKind::Mixed;
            let decode = if self.speculative_widths.is_empty() {
                GraphKind::Decode
            } else {
                GraphKind::Speculative
            };
            for (slot, entry) in self.slots.iter().enumerate() {
                let Some(request) = entry.request.as_ref() else {
                    continue;
                };
                let offered = mask & (1 << slot) != 0;
                if offered && terminal_cleanup(request) {
                    finishing[f] = (slot, values[slot].finish(first_ms, total_ms));
                    f += 1;
                    continue;
                }
                let promoted_kind = offered
                    .then(|| self.following_kind(request, kind))
                    .flatten();
                let ready_kind = self
                    .eligible(request)
                    .then(|| self.request_kind(request))
                    .flatten();
                let accepts = |k: GraphKind| {
                    if mixed {
                        self.mixed_allows_request(request, batch, width, prefill)
                            && ((k == GraphKind::Prefill && !request.deferred_prefill) || k == decode)
                    } else {
                        k == following
                    }
                };
                let (role, promoted) = if let Some(k) = promoted_kind.filter(|k| accepts(*k)) {
                    (k, true)
                } else if let Some(k) = ready_kind.filter(|k| accepts(*k)) {
                    (k, false)
                } else {
                    continue;
                };
                let extent = if mixed && role == GraphKind::Prefill {
                    prefill
                } else {
                    width
                };
                if role.is_prefill() {
                    let cut = self.estimated_checkpoint_cut(request);
                    if self.prefill_work_through(request, extent, cut) == 0 {
                        continue;
                    }
                }
                let preceding = if horizon == 0 { 0 } else { duration_ns };
                let offer = (
                    slot,
                    self.cached_lane_value_within(
                        request,
                        role,
                        batch,
                        extent,
                        preceding,
                        horizon,
                        values[slot],
                        curves,
                    ),
                );
                if mixed && role == GraphKind::Prefill {
                    let best = &mut prompts[usize::from(promoted)];
                    if best.is_none_or(|(_, value)| offer.1 > value) {
                        *best = Some(offer);
                    }
                    continue;
                }
                if promoted {
                    preparing[p] = offer;
                    p += 1;
                } else {
                    ready[r] = offer;
                    r += 1;
                }
            }
            for prompt in std::iter::once(None).chain(prompts.into_iter().enumerate().filter_map(
                |(promoted, offer)| offer.map(|(slot, value)| Some((slot, value, promoted == 1))),
            )) {
                let preparing_prompt = usize::from(prompt.is_some_and(|(_, _, promoted)| promoted));
                let Some((selected, _, mut value)) = best_two_stage_cohort::<REQUEST_LANES>(
                    &preparing[..p],
                    &ready[..r],
                    &finishing[..f],
                    capacity - preparing_prompt,
                    batch - usize::from(prompt.is_some()),
                    1 - preparing_prompt,
                ) else {
                    continue;
                };
                let mut selected = selected;
                if let Some((slot, work, promoted)) = prompt {
                    value += work;
                    if promoted {
                        selected |= 1 << slot;
                    }
                }
                let rate = ValueRate::new(horizon, value, age_price);
                if best.is_none_or(|(_, old)| rate.compare(old).is_gt()) {
                    best = Some((fill(selected), rate));
                }
            }
        };
        for &width in &self.prefill_catalog {
            consider(GraphKind::Prefill, 1, width, 0);
        }
        for &width in &self.terminal_prefill_catalog {
            consider(GraphKind::TerminalPrefill, 1, width, 0);
        }
        for &width in &self.scored_prefill_catalog {
            consider(GraphKind::ScoredPrefill, 1, width, 0);
        }
        for &batch in self.costs.batches(GraphKind::Resume) {
            consider(GraphKind::Resume, batch, 1, 0);
        }
        if self.speculative_widths.is_empty() {
            for &batch in self.costs.batches(GraphKind::Decode) {
                consider(GraphKind::Decode, batch, 1, 0);
            }
        } else {
            for &(batch, ref widths) in &self.speculative_catalog {
                for &width in widths {
                    consider(GraphKind::Speculative, batch, width, 0);
                }
            }
        }
        for &(batch, width, prefill) in &self.mixed_catalog {
            consider(GraphKind::Mixed, batch, width, prefill);
        }
        drop(consider);
        let cold_seed_packed = age_price > 0.0
            && discovery.has_measured_decode
            && !discovery.has_measured_ordinary_prefill;
        let mut smallest_packed_seed: Option<(usize, usize, usize, u8, PackedCohort)> = None;
        for &(following, batch, width, packed) in &self.packed_prefill_catalog {
            let Some(raw_ns) = self.costs.packed_prefill_duration(following, batch, width, packed) else {
                continue;
            };
            if raw_ns == 0 && cold_seed_packed {
                if discovery.yield_backed_off_cold_seed && discovery.ordinary_cold_seed_backed_off {
                    continue;
                }
                if !discovery.ordinary_cold_seed_exhausted
                    && min_solo_ordinary_seed.is_some_and(|solo| packed >= solo)
                {
                    continue;
                }
            }
            let non_terminal = self.is_non_terminal_prefill_step(following, batch, width, packed);
            let (offers, n) = self.packed_prefill_offers(
                following,
                width,
                non_terminal,
                values,
                age_price,
                &mut prefill_plans,
                Some((mask, kind)),
            );
            let Some(choice) =
                Self::select_packed_prefill_cohort(&offers[..n], batch, packed, Some(capacity))
            else {
                continue;
            };
            if raw_ns == 0 && cold_seed_packed && !discovery.ordinary_cold_seed_exhausted {
                let shape_key = (packed, batch, width, following as u8);
                if smallest_packed_seed
                    .as_ref()
                    .is_none_or(|&(p, b, w, k, _)| shape_key < (p, b, w, k))
                {
                    smallest_packed_seed = Some((packed, batch, width, following as u8, choice));
                }
                continue;
            }
            let ns = if raw_ns > 0 {
                raw_ns
            } else if age_price > 0.0 {
                let max_pos = bits(choice.mask)
                    .map(|s| self.slots[s].request.as_ref().unwrap().scheduled_consumed)
                    .max()
                    .unwrap_or(0);
                self.costs
                    .interpolated_packed_prefill_duration(following, packed, max_pos)
                    .unwrap_or(0)
            } else {
                0
            };
            let horizon = if ns == 0 || duration_ns == 0 {
                0
            } else {
                ns.saturating_add(duration_ns)
            };
            let total_ms = horizon as f64 / 1e6;
            let first_ms = duration_ns as f64 / 1e6;
            let mut selected = choice.promoted_mask;
            let mut value = choice.total_value;
            self.fill_finishing_lanes(
                mask,
                &mut selected,
                &mut value,
                capacity.saturating_sub(choice.promoted_count()),
                first_ms,
                total_ms,
                values,
            );
            let rate = ValueRate::new(horizon, value, age_price);
            if best.is_none_or(|(_, old)| rate.compare(old).is_gt()) {
                best = Some((fill(selected), rate));
            }
        }
        if let Some((_, _, _, _, choice)) = smallest_packed_seed {
            let first_ms = duration_ns as f64 / 1e6;
            let mut selected = choice.promoted_mask;
            let mut value = choice.total_value;
            self.fill_finishing_lanes(
                mask,
                &mut selected,
                &mut value,
                capacity.saturating_sub(choice.promoted_count()),
                first_ms,
                0.0,
                values,
            );
            let rate = ValueRate::new(0, value, age_price);
            if best.is_none_or(|(_, old)| rate.compare(old).is_gt()) {
                best = Some((fill(selected), rate));
            }
        }
        let mut terminal = [(0, 0.0); REQUEST_LANES];
        let mut count = 0;
        for slot in
            bits(mask).filter(|s| terminal_cleanup(self.slots[*s].request.as_ref().unwrap()))
        {
            let ms = duration_ns as f64 / 1e6;
            terminal[count] = (slot, values[slot].finish(ms, ms));
            count += 1;
        }
        if count > 0 {
            let selected = best_cohort::<REQUEST_LANES>(&terminal[..count], capacity);
            let immediate = terminal[..count]
                .iter()
                .filter(|(s, _)| selected & (1 << s) != 0)
                .map(|(_, v)| v)
                .sum();
            let rate = ValueRate::new(duration_ns, immediate, age_price);
            if best.is_none_or(|(_, old)| rate.compare(old).is_gt()) {
                best = Some((fill(selected), rate));
            }
        }
        best
    }

    fn lane_tokens(&self, r: &LiveRequest, kind: GraphKind, capacity: usize) -> usize {
        match kind {
            GraphKind::Prefill | GraphKind::TerminalPrefill | GraphKind::ScoredPrefill => self.prefill_work(r, capacity),
            GraphKind::Decode => 1,
            GraphKind::Speculative => {
                self.speculative_tokens(r, capacity)
            }
            _ => 0,
        }
    }

    fn cached_expected_tokens(
        &self,
        r: &LiveRequest,
        batch: usize,
        tokens: usize,
        optimistic: bool,
        curves: &mut CurveCache,
    ) -> f64 {
        if tokens <= 1 {
            return f64::from(tokens != 0);
        }
        let alpha = self.policy.alpha_for_batch(batch);
        let curve = curves.get_or_insert_with(
            r.handle.slot as usize,
            alpha,
            optimistic,
            || self.speculative_curve(r, optimistic),
        );
        super::rounds::forecast_tokens(curve, tokens)
    }

    fn prefill_lane_value(
        &self,
        r: &LiveRequest,
        kind: GraphKind,
        tokens: usize,
        value: LaneValue,
    ) -> f64 {
        let end = r.scheduled_consumed as usize + tokens;
        let first_output = r.prefill_emits_token(end);
        let initial = r.initial_prefill_tokens();
        let mut val = value.prefill_within(tokens, initial, first_output);
        if !first_output
            && kind == GraphKind::TerminalPrefill
            && r.deferred_prefill
            && value.first_output_value > 0.0
            && tokens > 0
            && self.estimated_checkpoint_cut(r) == Some(end)
            && self.fits_single_prefill_from(r, r.admission_reused_tokens as usize)
        {
            let reconciled = end.saturating_sub(r.prefix_tokens as usize);
            if reconciled > tokens {
                let old_frac = tokens as f64 / initial.max(tokens).max(1) as f64;
                let new_frac = reconciled as f64 / initial.max(reconciled).max(1) as f64;
                val += value.first_output_value * (new_frac - old_frac).max(0.0);
            }
        }
        val
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn cached_lane_value(
        &self,
        r: &LiveRequest,
        kind: GraphKind,
        batch: usize,
        capacity: usize,
        duration_ns: u64,
        value: LaneValue,
        curves: &mut CurveCache,
    ) -> f64 {
        self.cached_lane_value_within(r, kind, batch, capacity, 0, duration_ns, value, curves)
    }

    #[allow(clippy::too_many_arguments)]
    fn cached_lane_value_within(
        &self,
        r: &LiveRequest,
        kind: GraphKind,
        batch: usize,
        capacity: usize,
        preceding_ns: u64,
        horizon_ns: u64,
        value: LaneValue,
        curves: &mut CurveCache,
    ) -> f64 {
        self.cached_lane_value_for_tokens_within(
            r,
            kind,
            batch,
            self.lane_tokens(r, kind, capacity),
            preceding_ns,
            horizon_ns,
            value,
            curves,
        )
    }

    #[cfg(test)]
    pub(super) fn lane_value_for_tokens_within(
        &self,
        r: &LiveRequest,
        kind: GraphKind,
        batch: usize,
        tokens: usize,
        preceding_ns: u64,
        horizon_ns: u64,
        value: LaneValue,
    ) -> f64 {
        let mut curves = CurveCache::new(false);
        self.cached_lane_value_for_tokens_within(
            r,
            kind,
            batch,
            tokens,
            preceding_ns,
            horizon_ns,
            value,
            &mut curves,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn cached_lane_value_for_tokens_within(
        &self,
        r: &LiveRequest,
        kind: GraphKind,
        batch: usize,
        tokens: usize,
        preceding_ns: u64,
        horizon_ns: u64,
        value: LaneValue,
        curves: &mut CurveCache,
    ) -> f64 {
        match kind {
            GraphKind::Prefill | GraphKind::TerminalPrefill | GraphKind::ScoredPrefill => {
                self.prefill_lane_value(r, kind, tokens, value)
            }
            GraphKind::Decode | GraphKind::Speculative => value.decode_within(
                self.cached_expected_tokens(r, batch, tokens, false, curves),
                preceding_ns as f64 / 1e6,
                horizon_ns as f64 / 1e6,
            ),
            GraphKind::Resume => {
                value.decode_within(1.0, preceding_ns as f64 / 1e6, horizon_ns as f64 / 1e6)
            }
            _ => self.prerequisite_value(r, kind, horizon_ns, value, curves),
        }
    }

    /// Rate of the cheapest sequence of measured solo prefill launches that starts with
    /// `(kind, capacity)` and reaches the end of the request's current prefill segment.
    /// Returns `None` when the launch finishes the segment, starts a cheapest cover, uses
    /// atomic spans, or has no measured cover.
    #[allow(clippy::too_many_arguments)]
    fn prefill_sequence_rate(
        &self,
        cover_cache: &mut PrefillCoverCache,
        slot: usize,
        r: &LiveRequest,
        kind: GraphKind,
        capacity: usize,
        work: usize,
        cut: Option<usize>,
        duration_ns: u64,
        value: LaneValue,
        age_price: f64,
    ) -> Option<ValueRate> {
        if duration_ns == 0 || !r.prefill_spans.is_empty() {
            return None;
        }
        let segment = self.prefill_work_through(r, usize::MAX, cut);
        if work >= segment {
            return None;
        }
        let start = Self::prefill_cursor(r);
        let end = start.saturating_add(segment);
        let start_deferred = !r.prompt_logprobs
            && !self.terminal_prefill_catalog.is_empty()
            && r.deferred_prefill;
        let next_deferred = if r.prompt_logprobs
            || self.terminal_prefill_catalog.is_empty()
            || kind == GraphKind::TerminalPrefill
        {
            false
        } else if self.is_non_terminal_prefill(kind, capacity) {
            true
        } else {
            r.deferred_prefill
        };
        let (best_ns, rest_ns, has_terminal_catalog) = cover_cache.cover_pair(
            self,
            slot,
            r.prompt_logprobs,
            start,
            end,
            start_deferred,
            work,
            next_deferred,
            age_price,
        )?;
        let sequence_ns = duration_ns.saturating_add(rest_ns);
        if sequence_ns <= best_ns {
            return None;
        }
        let finishing_kind = if r.prompt_logprobs {
            GraphKind::ScoredPrefill
        } else if has_terminal_catalog
            && (r.deferred_prefill || cut == Some(end) || end == r.prompt_tokens)
        {
            GraphKind::TerminalPrefill
        } else {
            GraphKind::Prefill
        };
        let total = self.prefill_lane_value(r, finishing_kind, segment, value);
        Some(ValueRate::sequence(duration_ns, sequence_ns, total, age_price))
    }

    #[allow(clippy::too_many_arguments)]
    fn add_prefill_candidate(
        &self, output: &mut Vec<Candidate>, kind: GraphKind, capacity: usize, mask: u64,
        values: &[LaneValue; REQUEST_LANES], age_price: f64,
        discovery: cost::PrefillDiscoveryAvailability,
        prefill_plans: &mut [PrefillSlotPlan; REQUEST_LANES],
        cover_cache: &mut PrefillCoverCache,
    ) {
        let Some(predictor) = self.costs.prefill_entry(kind, capacity) else { return; };
        let mut winner: Option<(usize, usize, u64, ValueRate, bool)> = None;
        let mut last_interp: Option<(usize, u64, Option<u64>)> = None;
        for slot in bits(mask) {
            let r = self.slots[slot].request.as_ref().unwrap();
            let (cut, terminal_only) = self.prefill_slot_state(&mut prefill_plans[slot], r, age_price);
            if kind == GraphKind::Prefill && terminal_only { continue; }
            let work = self.prefill_work_through(r, capacity, cut);
            if work == 0 || self.resolve_prefill_kind(r, capacity, work, cut) != kind { continue; }
            let Some((slot_ns, cold_seed)) = self.prefill_candidate_ns(
                &mut prefill_plans[slot], r, kind, capacity, work, age_price, predictor, discovery, &mut last_interp,
            ) else {
                continue;
            };
            let mut rate = ValueRate::new(slot_ns, self.prefill_lane_value(r, kind, work, values[slot]), age_price);
            // A solo prefill launch off the cheapest cover is worth no more than the sequence it
            // starts, preventing full smaller chunks from stranding padded tails.
            if predictor.is_some()
                && let Some(seq_rate) = self.prefill_sequence_rate(
                    cover_cache, slot, r, kind, capacity, work, cut, slot_ns, values[slot], age_price,
                )
                && seq_rate.score < rate.score
            {
                rate = seq_rate;
            }
            if winner.is_none_or(|(best_slot, _, _, best_rate, _)| match rate.compare(best_rate) {
                std::cmp::Ordering::Greater => true,
                std::cmp::Ordering::Equal => slot < best_slot,
                std::cmp::Ordering::Less => false,
            }) {
                winner = Some((slot, work, slot_ns, rate, cold_seed));
            }
        }
        let Some((slot, work, duration_ns, rate, cold_seed_prefill)) = winner else { return; };
        // `materialize` computes the authoritative `plan_requires_feedback` after
        // checkpoint cuts and any prefill resizing are resolved.
        output.push(Candidate {
            host_lengths: None, draft_tokens: 0, packed_token_capacity: 0, kind, mask: 1u64 << slot,
            batch: 1, capacity, prefill_capacity: 0, prefill_slot: None, work, duration_ns, rate,
            feedback: !kind.pipelines(),
            cold_seed_prefill,
        });
    }

    pub(super) fn is_text_only_prefill_request(r: &LiveRequest) -> bool {
        !r.prompt_logprobs
            && r.image_slot.is_none()
            && r.audio_slot.is_none()
            && !r.audio_encode_pending
            && r.vision_patches.is_empty()
            && r.conditioned_windows.is_empty()
    }

    /// Select the highest-value packed prefill cohort of `2..=batch` lanes whose aggregate token
    /// work fits within `packed`. When `promoted_limit` is `Some(cap)`, at least one promoted lane
    /// (and at most `cap` promoted lanes) is reserved before ready lanes can fill the remaining
    /// slots, matching two-stage continuation semantics.
    pub(super) fn select_packed_prefill_cohort(
        offers: &[(usize, usize, f64, bool)],
        batch: usize,
        packed: usize,
        promoted_limit: Option<usize>,
    ) -> Option<PackedCohort> {
        let count = offers.len();
        if count < 2 || batch < 2 || promoted_limit == Some(0) {
            return None;
        }
        // Compute each offer's smallest legal partner in O(N) so unpairable offers
        // (`work + min_partner > packed`, including `work == packed`) cannot claim the
        // first or seeded slot and poison both greedy passes when valid cohorts exist.
        let mut min1 = (usize::MAX, usize::MAX);
        let mut min2_work = usize::MAX;
        let mut min_ready_work = usize::MAX;
        for (i, &(_, work, _, promoted)) in offers.iter().enumerate() {
            if work < min1.0 {
                min2_work = min1.0;
                min1 = (work, i);
            } else if work < min2_work {
                min2_work = work;
            }
            if !promoted && work < min_ready_work {
                min_ready_work = work;
            }
        }
        let mut base = [0usize; REQUEST_LANES];
        let mut pairable = 0usize;
        for (i, &(_, work, _, promoted)) in offers.iter().enumerate() {
            let min_partner = if promoted && promoted_limit == Some(1) {
                min_ready_work
            } else if i == min1.1 {
                min2_work
            } else {
                min1.0
            };
            if min_partner < usize::MAX && work.saturating_add(min_partner) <= packed {
                base[pairable] = i;
                pairable += 1;
            }
        }
        if pairable < 2 {
            return None;
        }
        let mut best: Option<PackedCohort> = None;
        for by_density in [false, true] {
            let mut order = base;
            order[..pairable].sort_unstable_by(|&a, &b| {
                let (sa, wa, va, _) = offers[a];
                let (sb, wb, vb, _) = offers[b];
                let primary = if by_density {
                    (vb / wb as f64)
                        .total_cmp(&(va / wa as f64))
                        .then_with(|| vb.total_cmp(&va))
                } else {
                    vb.total_cmp(&va)
                };
                primary.then_with(|| wa.cmp(&wb)).then_with(|| sa.cmp(&sb))
            });
            let mut mask = 0u64;
            let mut promoted_mask = 0u64;
            let mut lengths = [0usize; REQUEST_LANES];
            let mut total_work = 0usize;
            let mut total_value = 0.0f64;

            // In continuation valuation, seed the best pairable promoted lane first so ready lanes
            // cannot crowd out all promoted lanes and spuriously reject a valid cohort.
            let mut seeded: Option<usize> = None;
            if promoted_limit.is_some() {
                if let Some(&idx) = order[..pairable].iter().find(|&&i| offers[i].3) {
                    let (slot, work, val, _) = offers[idx];
                    mask |= 1u64 << slot;
                    promoted_mask |= 1u64 << slot;
                    lengths[slot] = work;
                    total_work = work;
                    total_value = val;
                    seeded = Some(idx);
                } else {
                    return None;
                }
            }
            for &idx in &order[..pairable] {
                if mask.count_ones() as usize == batch {
                    break;
                }
                if seeded == Some(idx) {
                    continue;
                }
                let (slot, work, val, promoted) = offers[idx];
                if total_work + work > packed {
                    continue;
                }
                if promoted
                    && promoted_limit.is_some_and(|cap| promoted_mask.count_ones() as usize == cap)
                {
                    continue;
                }
                mask |= 1u64 << slot;
                lengths[slot] = work;
                total_work += work;
                total_value += val;
                if promoted {
                    promoted_mask |= 1u64 << slot;
                }
            }
            if mask.count_ones() < 2 {
                continue;
            }
            let candidate = PackedCohort {
                mask,
                promoted_mask,
                lengths,
                total_work,
                total_value,
            };
            let better = best.as_ref().is_none_or(|prev| {
                candidate
                    .total_value
                    .total_cmp(&prev.total_value)
                    .then_with(|| candidate.selected().cmp(&prev.selected()))
                    .then_with(|| candidate.total_work.cmp(&prev.total_work))
                    .then_with(|| prev.mask.cmp(&candidate.mask))
                    .is_gt()
            });
            if better {
                best = Some(candidate);
            }
        }
        best
    }

    #[allow(clippy::too_many_arguments)]
    fn fill_finishing_lanes(
        &self,
        mask: u64,
        selected: &mut u64,
        value: &mut f64,
        remaining_capacity: usize,
        first_ms: f64,
        total_ms: f64,
        values: &[LaneValue; REQUEST_LANES],
    ) {
        if remaining_capacity == 0 {
            return;
        }
        let mut finishing = [(0usize, 0.0); REQUEST_LANES];
        let mut f = 0;
        for (other_slot, other_entry) in self.slots.iter().enumerate() {
            if mask & (1 << other_slot) == 0 || *selected & (1 << other_slot) != 0 {
                continue;
            }
            if other_entry.request.as_ref().is_some_and(terminal_cleanup) {
                finishing[f] = (other_slot, values[other_slot].finish(first_ms, total_ms));
                f += 1;
            }
        }
        if f > 0 {
            let extra = best_cohort::<REQUEST_LANES>(&finishing[..f], remaining_capacity);
            *selected |= extra;
            *value += finishing[..f]
                .iter()
                .filter(|(s, _)| extra & (1 << s) != 0)
                .map(|(_, v)| *v)
                .sum::<f64>();
        }
    }

    fn packed_prefill_offers(
        &self,
        kind: GraphKind,
        width: usize,
        non_terminal: bool,
        values: &[LaneValue; REQUEST_LANES],
        age_price: f64,
        prefill_plans: &mut [PrefillSlotPlan; REQUEST_LANES],
        continuation: Option<(u64, GraphKind)>,
    ) -> ([(usize, usize, f64, bool); REQUEST_LANES], usize) {
        let mut offers = [(0usize, 0usize, 0.0f64, false); REQUEST_LANES];
        let mut count = 0usize;
        for (slot, entry) in self.slots.iter().enumerate() {
            let Some(request) = entry.request.as_ref() else {
                continue;
            };
            if !Self::is_text_only_prefill_request(request) {
                continue;
            }
            let promoted = match continuation {
                Some((mask, current_kind)) => {
                    let offered = mask & (1 << slot) != 0;
                    let promoted = offered
                        && !terminal_cleanup(request)
                        && self.following_kind(request, current_kind) == Some(GraphKind::Prefill);
                    let ready = !offered
                        && self.eligible(request)
                        && self.request_kind(request) == Some(GraphKind::Prefill);
                    if !promoted && !ready {
                        continue;
                    }
                    promoted
                }
                None => {
                    if !self.eligible(request)
                        || self.request_kind(request) != Some(GraphKind::Prefill)
                    {
                        continue;
                    }
                    false
                }
            };
            let (cut, terminal_only) =
                self.prefill_slot_state(&mut prefill_plans[slot], request, age_price);
            let work = self.prefill_work_through(request, width, cut);
            if work == 0
                || !self.packed_prefill_lane_compatible(
                    request,
                    kind,
                    non_terminal,
                    terminal_only,
                    work,
                    cut,
                )
            {
                continue;
            }
            let val = self.prefill_lane_value(request, kind, work, values[slot]);
            offers[count] = (slot, work, val, promoted);
            count += 1;
        }
        (offers, count)
    }

    fn packed_prefill_lane_compatible(
        &self,
        r: &LiveRequest,
        kind: GraphKind,
        non_terminal: bool,
        terminal_only: bool,
        work: usize,
        cut: Option<usize>,
    ) -> bool {
        if kind == GraphKind::TerminalPrefill {
            return true;
        }
        if r.deferred_prefill {
            return false;
        }
        if !non_terminal {
            return true;
        }
        if terminal_only {
            return false;
        }
        let start = Self::prefill_cursor(r);
        let next_stop = cut
            .unwrap_or(r.prompt_tokens)
            .min(r.prefill_limit())
            .min(r.prompt_tokens);
        let end = start.saturating_add(work);
        let window = self.terminal_prefill_window();
        !(end >= next_stop || (window > 0 && next_stop.saturating_sub(end) <= window))
    }

    #[allow(clippy::too_many_arguments)]
    fn packed_prefill_candidates(
        &self,
        output: &mut Vec<Candidate>,
        values: &[LaneValue; REQUEST_LANES],
        age_price: f64,
        discovery: cost::PrefillDiscoveryAvailability,
        min_solo_ordinary_seed: Option<usize>,
        prefill_plans: &mut [PrefillSlotPlan; REQUEST_LANES],
    ) {
        let cold_seed_mode = age_price > 0.0
            && discovery.has_measured_decode
            && !discovery.has_measured_ordinary_prefill;
        let mut smallest_cold_seed: Option<(usize, usize, usize, u8, Candidate)> = None;
        for &(kind, batch, width, packed) in &self.packed_prefill_catalog {
            let Some(raw_duration_ns) = self.costs.packed_prefill_duration(kind, batch, width, packed)
            else {
                continue;
            };
            if raw_duration_ns == 0 && cold_seed_mode {
                if discovery.yield_backed_off_cold_seed && discovery.ordinary_cold_seed_backed_off {
                    continue;
                }
                if !discovery.ordinary_cold_seed_exhausted
                    && min_solo_ordinary_seed.is_some_and(|solo| packed >= solo)
                {
                    continue;
                }
            }
            let non_terminal = self.is_non_terminal_prefill_step(kind, batch, width, packed);
            let (offers, count) = self.packed_prefill_offers(
                kind,
                width,
                non_terminal,
                values,
                age_price,
                prefill_plans,
                None,
            );
            let Some(choice) =
                Self::select_packed_prefill_cohort(&offers[..count], batch, packed, None)
            else {
                continue;
            };
            if raw_duration_ns == 0 && cold_seed_mode && !discovery.ordinary_cold_seed_exhausted {
                let shape_key = (packed, batch, width, kind as u8);
                if smallest_cold_seed
                    .as_ref()
                    .is_none_or(|&(p, b, w, k, _)| shape_key < (p, b, w, k))
                {
                    let rate = ValueRate::new(0, choice.total_value, age_price);
                    smallest_cold_seed = Some((
                        packed,
                        batch,
                        width,
                        kind as u8,
                        Candidate {
                            host_lengths: Some(choice.lengths),
                            draft_tokens: 0,
                            packed_token_capacity: packed,
                            kind,
                            mask: choice.mask,
                            batch,
                            capacity: width,
                            prefill_capacity: 0,
                            prefill_slot: None,
                            work: choice.total_work,
                            duration_ns: 0,
                            rate,
                            feedback: !kind.pipelines(),
                            cold_seed_prefill: true,
                        },
                    ));
                }
                continue;
            }
            let duration_ns = if raw_duration_ns > 0 {
                raw_duration_ns
            } else if age_price > 0.0 {
                let max_pos = bits(choice.mask)
                    .map(|s| self.slots[s].request.as_ref().unwrap().scheduled_consumed)
                    .max()
                    .unwrap_or(0);
                self.costs
                    .interpolated_packed_prefill_duration(kind, packed, max_pos)
                    .unwrap_or(0)
            } else {
                0
            };
            let rate = ValueRate::new(duration_ns, choice.total_value, age_price);
            output.push(Candidate {
                host_lengths: Some(choice.lengths),
                draft_tokens: 0,
                packed_token_capacity: packed,
                kind,
                mask: choice.mask,
                batch,
                capacity: width,
                prefill_capacity: 0,
                prefill_slot: None,
                work: choice.total_work,
                duration_ns,
                rate,
                feedback: !kind.pipelines(),
                cold_seed_prefill: false,
            });
        }
        if let Some((packed_seed, _, _, _, seed_candidate)) = smallest_cold_seed {
            output.retain(|c| {
                !(c.cold_seed_prefill
                    && c.batch == 1
                    && matches!(c.kind, GraphKind::Prefill | GraphKind::TerminalPrefill)
                    && c.capacity > packed_seed)
            });
            output.push(seed_candidate);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn add_candidate(
        &self,
        output: &mut Vec<Candidate>,
        kind: GraphKind,
        batch: usize,
        capacity: usize,
        mask: u64,
        values: &[LaneValue; REQUEST_LANES],
        age_price: f64,
        discovery: cost::PrefillDiscoveryAvailability,
        curves: &mut CurveCache,
    ) {
        if kind == GraphKind::Speculative {
            let mut shallow_mask = 0u64;
            let mut deep_mask = 0u64;
            for slot in bits(mask) {
                let pos = self.slots[slot].request.as_ref().unwrap().scheduled_consumed;
                if cost::spec_context_bin_for_pos(pos) == 0 {
                    shallow_mask |= 1u64 << slot;
                } else {
                    deep_mask |= 1u64 << slot;
                }
            }
            if shallow_mask != 0 && deep_mask != 0 {
                self.add_candidate_for_spec_bin(
                    output, kind, batch, capacity, shallow_mask, 0, 0, values, age_price,
                    discovery, curves,
                );
                self.add_candidate_for_spec_bin(
                    output, kind, batch, capacity, mask, deep_mask, 1, values, age_price,
                    discovery, curves,
                );
            } else {
                let spec_bin = usize::from(deep_mask != 0);
                self.add_candidate_for_spec_bin(
                    output, kind, batch, capacity, mask, 0, spec_bin, values, age_price,
                    discovery, curves,
                );
            }
            return;
        }
        self.add_candidate_for_spec_bin(
            output, kind, batch, capacity, mask, 0, 0, values, age_price, discovery, curves,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn add_candidate_for_spec_bin(
        &self,
        output: &mut Vec<Candidate>,
        kind: GraphKind,
        batch: usize,
        capacity: usize,
        mask: u64,
        require_mask: u64,
        spec_bin: usize,
        values: &[LaneValue; REQUEST_LANES],
        age_price: f64,
        discovery: cost::PrefillDiscoveryAvailability,
        curves: &mut CurveCache,
    ) {
        let Some(duration_ns) = (if kind == GraphKind::Speculative {
            self.costs.speculative_duration_for_bin(spec_bin, batch, capacity)
        } else {
            self.costs.duration(kind, batch, capacity)
        }) else {
            return;
        };
        let mut offers = [(0usize, 0.0); REQUEST_LANES];
        let mut count = 0;
        for slot in bits(mask) {
            let r = self.slots[slot].request.as_ref().unwrap();
            if kind == GraphKind::Vision && capacity < r.vision_patches[0] {
                continue;
            }
            offers[count] = (
                slot,
                self.cached_lane_value(r, kind, batch, capacity, duration_ns, values[slot], curves),
            );
            count += 1;
        }
        if count == 0 {
            return;
        }
        let selected = if require_mask == 0 {
            best_cohort::<REQUEST_LANES>(&offers[..count], batch)
        } else {
            let unconstrained = best_cohort::<REQUEST_LANES>(&offers[..count], batch);
            if (unconstrained & require_mask) != 0 {
                unconstrained
            } else {
                let Some(&(best_req_slot, _)) = offers[..count]
                    .iter()
                    .filter(|&&(slot, _)| (require_mask & (1u64 << slot)) != 0)
                    .max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0)))
                else {
                    return;
                };
                if batch <= 1 {
                    1u64 << best_req_slot
                } else {
                    let mut rest = [(0usize, 0.0); REQUEST_LANES];
                    let mut rest_count = 0;
                    for &offer in &offers[..count] {
                        if offer.0 != best_req_slot {
                            rest[rest_count] = offer;
                            rest_count += 1;
                        }
                    }
                    (1u64 << best_req_slot)
                        | best_cohort::<REQUEST_LANES>(&rest[..rest_count], batch - 1)
                }
            }
        };
        debug_assert!(
            kind != GraphKind::Speculative || self.active_spec_bin_for_mask(selected) == spec_bin
        );
        let expected = offers[..count]
            .iter()
            .filter(|(s, _)| selected & (1 << s) != 0)
            .map(|(_, v)| v)
            .sum();
        let drafts = if kind == GraphKind::Speculative { capacity - 1 } else { 0 };
        let packed = if kind == GraphKind::Speculative { batch * capacity } else { 0 };
        let key = cost::Key {
            drafts,
            kind,
            batch,
            tokens: capacity,
            prefill: 0,
            packed,
        };
        let feedback = if kind == GraphKind::Speculative {
            self.costs
                .duration_for_spec_bin(key, spec_bin)
                .is_none_or(|ns| ns == 0)
        } else {
            self.costs.duration_key(key).is_none_or(|ns| ns == 0)
        } || !kind.pipelines()
            || bits(selected).any(|slot| {
                self.requires_sync_grammar(
                    self.slots[slot].request.as_ref().unwrap(),
                    (kind, batch, drafts, capacity, packed, 0),
                )
            });
        let (selected, rate) = self
            .continuation_candidate(
                kind,
                batch,
                duration_ns,
                &offers[..count],
                values,
                age_price,
                discovery,
                curves,
            )
            .unwrap_or_else(|| (selected, ValueRate::new(duration_ns, expected, age_price)));
        output.push(Candidate { host_lengths: None, draft_tokens: drafts, packed_token_capacity: packed,
            kind,
            mask: selected,
            batch,
            capacity,
            prefill_capacity: 0,
            prefill_slot: None,
            work: 0,
            duration_ns,
            rate,
            feedback,
            cold_seed_prefill: false,
        });
    }

    pub(super) fn candidate_services_age_priced_lane(&self, c: &Candidate) -> bool {
        match c.kind {
            GraphKind::Decode | GraphKind::Speculative | GraphKind::Resume => c.mask != 0,
            GraphKind::Mixed => {
                c.prefill_slot
                    .map_or(c.mask != 0, |slot| (c.mask & !(1u64 << slot)) != 0)
            }
            GraphKind::Snapshot => bits(c.mask).any(|slot| {
                self.slots[slot]
                    .request
                    .as_ref()
                    .is_some_and(|r| !r.prefill_only && terminal_cleanup(r))
            }),
            _ => false,
        }
    }

    fn eligible_mask(&self, kind: GraphKind) -> u64 {
        let expected = if kind == GraphKind::TerminalPrefill {
            GraphKind::Prefill
        } else {
            kind
        };
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(slot, entry)| {
                entry
                    .request
                    .as_ref()
                    .filter(|r| self.eligible(r) && self.request_kind(r) == Some(expected))
                    .map(|_| 1u64 << slot)
            })
            .fold(0, |a, b| a | b)
    }

    #[cfg(test)]
    pub(super) fn candidates(
        &self,
        output: &mut Vec<Candidate>,
        values: &[LaneValue; REQUEST_LANES],
        age_price: f64,
    ) {
        let mut curves = CurveCache::new(false);
        self.candidates_with_curves(output, values, age_price, &mut curves);
    }

    pub(super) fn candidates_with_curves(
        &self,
        output: &mut Vec<Candidate>,
        values: &[LaneValue; REQUEST_LANES],
        age_price: f64,
        curves: &mut CurveCache,
    ) {
        output.clear();
        // Request and forecast state stay fixed within a candidate pass; evaluate each lane curve at most once.
        self.mixed_candidates_with_curves(output, values, age_price, false, None, curves);
        self.packed_round_candidates_with_curves(output, values, age_price, false, curves);
        let mut discovery = self.costs.prefill_discovery_availability();
        let backoff_armed = age_price > 0.0
            && (discovery.ordinary_cold_seed_backed_off || discovery.scored_cold_seed_backed_off);
        if backoff_armed {
            // Emit non-prerequisite service kinds (Resume, Decode) first only while a
            // cold-seed backoff is armed, so we inspect actual emitted service candidates
            // without changing candidate emission order on normal passes.
            for kind in [GraphKind::Resume, GraphKind::Decode] {
                let mask = self.eligible_mask(kind);
                if mask == 0 {
                    continue;
                }
                for &batch in self.costs.batches(kind) {
                    self.add_candidate(
                        output, kind, batch, 1, mask, values, age_price, discovery, curves,
                    );
                }
            }
            let has_terminal_cleanup_snapshot = {
                let snap_mask = self.eligible_mask(GraphKind::Snapshot);
                snap_mask != 0
                    && bits(snap_mask).any(|slot| {
                        self.slots[slot]
                            .request
                            .as_ref()
                            .is_some_and(terminal_cleanup)
                    })
                    && self
                        .costs
                        .batches(GraphKind::Snapshot)
                        .iter()
                        .any(|&batch| self.costs.duration(GraphKind::Snapshot, batch, 1).is_some())
            };
            discovery.yield_backed_off_cold_seed = has_terminal_cleanup_snapshot
                || output
                    .iter()
                    .any(|c| self.candidate_services_age_priced_lane(c));
        }
        let mut prefill_plans = [PrefillSlotPlan::default(); REQUEST_LANES];
        let mut cover_cache = PrefillCoverCache::default();
        for kind in [
            GraphKind::Prefill,
            GraphKind::TerminalPrefill,
            GraphKind::ScoredPrefill,
            GraphKind::Vision,
            GraphKind::AudioEncode,
            GraphKind::Init,
            GraphKind::Restore,
            GraphKind::Snapshot,
            GraphKind::Resume,
            GraphKind::Decode,
        ] {
            if backoff_armed && matches!(kind, GraphKind::Resume | GraphKind::Decode) {
                continue;
            }
            let mask = self.eligible_mask(kind);
            if mask == 0 {
                continue;
            }
            if kind.is_prefill() {
                for &capacity in self.prefill_catalog(kind) {
                    self.add_prefill_candidate(
                        output, kind, capacity, mask, values, age_price, discovery,
                        &mut prefill_plans, &mut cover_cache,
                    );
                }
            } else if kind == GraphKind::Vision {
                for &capacity in &self.capabilities.vision.patch_capacities {
                    self.add_candidate(
                        output, kind, 1, capacity, mask, values, age_price, discovery, curves,
                    );
                }
            } else if kind == GraphKind::AudioEncode {
                self.add_candidate(
                    output, kind, 1, 1, mask, values, age_price, discovery, curves,
                );
            } else if kind == GraphKind::Speculative {
                for &(batch, ref widths) in &self.speculative_catalog {
                    for &capacity in widths {
                        self.add_candidate(
                            output, kind, batch, capacity, mask, values, age_price, discovery, curves,
                        );
                    }
                }
            } else {
                for &batch in self.costs.batches(kind) {
                    self.add_candidate(
                        output, kind, batch, 1, mask, values, age_price, discovery, curves,
                    );
                }
            }
        }
        let min_solo_ordinary_seed = output
            .iter()
            .filter(|c| {
                c.cold_seed_prefill
                    && c.batch == 1
                    && matches!(c.kind, GraphKind::Prefill | GraphKind::TerminalPrefill)
            })
            .map(|c| c.capacity)
            .min();
        self.packed_prefill_candidates(
            output,
            values,
            age_price,
            discovery,
            min_solo_ordinary_seed,
            &mut prefill_plans,
        );
        // Liveness fallback: never leave a backed-off cold seed suppressed if no
        // actual age-priced service candidate was emitted into `output`.
        if discovery.yield_backed_off_cold_seed
            && !output
                .iter()
                .any(|c| self.candidate_services_age_priced_lane(c))
        {
            discovery.yield_backed_off_cold_seed = false;
            for kind in [
                GraphKind::Prefill,
                GraphKind::TerminalPrefill,
                GraphKind::ScoredPrefill,
            ] {
                if !discovery.cold_seed_backed_off(kind) || discovery.has_measured_prefill_peer(kind) {
                    continue;
                }
                let mask = self.eligible_mask(kind);
                if mask == 0 {
                    continue;
                }
                for &capacity in self.prefill_catalog(kind) {
                    self.add_prefill_candidate(
                        output, kind, capacity, mask, values, age_price, discovery,
                        &mut prefill_plans, &mut cover_cache,
                    );
                }
            }
            if discovery.ordinary_cold_seed_backed_off && !discovery.has_measured_ordinary_prefill {
                let min_solo = output
                    .iter()
                    .filter(|c| {
                        c.cold_seed_prefill
                            && c.batch == 1
                            && matches!(c.kind, GraphKind::Prefill | GraphKind::TerminalPrefill)
                    })
                    .map(|c| c.capacity)
                    .min();
                self.packed_prefill_candidates(
                    output,
                    values,
                    age_price,
                    discovery,
                    min_solo,
                    &mut prefill_plans,
                );
            }
        }
    }

    #[cfg(test)]
    pub(super) fn mixed_candidates(
        &self,
        output: &mut Vec<Candidate>,
        values: &[LaneValue; REQUEST_LANES],
        age_price: f64,
        optimistic: bool,
    ) {
        let mut curves = CurveCache::new(optimistic);
        self.mixed_candidates_with_curves(output, values, age_price, optimistic, None, &mut curves);
    }

    pub(super) fn mixed_candidates_with_curves(
        &self,
        output: &mut Vec<Candidate>,
        values: &[LaneValue; REQUEST_LANES],
        age_price: f64,
        optimistic: bool,
        prompt_slot: Option<usize>,
        curves: &mut CurveCache,
    ) {
        let decode = if self.speculative_widths.is_empty() {
            GraphKind::Decode
        } else {
            GraphKind::Speculative
        };
        for &(batch, width, prefill) in &self.mixed_catalog {
            let Some(predictor) = self.costs.mixed_entry(batch, width, prefill) else {
                continue;
            };
            let decode_ns = predictor.map_or(0, |p| p.predict(0, 0));
            let prefill_unmeasured = predictor.is_none_or(|p| !p.has_positive_fill());
            let variable_cost = predictor.is_some_and(|p| !p.is_constant());
            let mut decoder_slots = [0usize; REQUEST_LANES];
            let mut decoder_count = 0usize;
            let mut prefill_slots = [(0usize, 0usize, 0u64); REQUEST_LANES];
            let mut prefill_count = 0usize;
            for (slot, entry) in self.slots.iter().enumerate() {
                let Some(r) = entry.request.as_ref().filter(|r| {
                    self.eligible(r) && self.mixed_allows_request(r, batch, width, prefill)
                }) else {
                    continue;
                };
                match self.request_kind(r) {
                    Some(GraphKind::Prefill)
                        if !r.deferred_prefill
                            && prompt_slot.is_none_or(|prompt| prompt == slot) =>
                    {
                        let work = self.prefill_work(r, prefill);
                        if work == 0 {
                            continue;
                        }
                        if prefill_unmeasured
                            && self.mixed_catalog.iter().any(|&(b, w, smaller)| {
                                b == batch
                                    && w == width
                                    && smaller < prefill
                                    && self.prefill_work(r, smaller) == work
                                    && self.mixed_allows_request(r, b, w, smaller)
                            })
                        {
                            continue;
                        }
                        prefill_slots[prefill_count] = (slot, work, r.scheduled_consumed);
                        prefill_count += 1;
                    }
                    Some(kind) if kind == decode => {
                        decoder_slots[decoder_count] = slot;
                        decoder_count += 1;
                    }
                    _ => {}
                }
            }
            let mut score_decoders = |duration_ns: u64, limit: usize| -> (u64, f64) {
                if decoder_count == 0 || limit == 0 {
                    return (0, 0.0);
                }
                let mut decoders = [(0usize, 0.0); REQUEST_LANES];
                for (idx, &slot) in decoder_slots[..decoder_count].iter().enumerate() {
                    let r = self.slots[slot].request.as_ref().unwrap();
                    let val = if optimistic {
                        let tokens = self.speculative_tokens(r, width);
                        values[slot].decode(
                            self.cached_expected_tokens(r, batch, tokens, true, curves),
                            duration_ns as f64 / 1e6,
                        )
                    } else {
                        self.cached_lane_value(r, decode, batch, width, duration_ns, values[slot], curves)
                    };
                    decoders[idx] = (slot, val);
                }
                let mask = best_cohort::<REQUEST_LANES>(&decoders[..decoder_count], limit);
                let expected = decoders[..decoder_count]
                    .iter()
                    .filter(|(s, _)| mask & (1 << s) != 0)
                    .map(|(_, v)| *v)
                    .sum::<f64>();
                (mask, expected)
            };
            let skip_unmeasured_decode = decode_ns == 0
                && decoder_count > 0
                && self.mixed_catalog.iter().any(|&(b, w, smaller)| {
                    b == batch
                        && w == width
                        && smaller < prefill
                        && decoder_slots[..decoder_count].iter().all(|&slot| {
                            self.mixed_allows_request(
                                self.slots[slot].request.as_ref().unwrap(),
                                b,
                                w,
                                smaller,
                            )
                        })
                });
            if prompt_slot.is_none() && !skip_unmeasured_decode {
                let (decode_mask, decode_expected) = score_decoders(decode_ns, batch);
                if decode_mask != 0 {
                    let rate = ValueRate::new(decode_ns, decode_expected, age_price);
                    output.push(Candidate {
                        host_lengths: None,
                        draft_tokens: 0,
                        packed_token_capacity: 0,
                        kind: GraphKind::Mixed,
                        mask: decode_mask,
                        batch,
                        capacity: width,
                        prefill_capacity: prefill,
                        prefill_slot: None,
                        work: 0,
                        duration_ns: decode_ns,
                        rate,
                        feedback: true,
                        cold_seed_prefill: false,
                    });
                }
            }
            if prefill_count == 0 {
                continue;
            }
            let best_prompt = if variable_cost {
                let pred = predictor.unwrap();
                let mut best: Option<(usize, u64, u64, ValueRate)> = None;
                for &(slot, work, start_pos) in &prefill_slots[..prefill_count] {
                    let slot_ns = pred.predict(work, start_pos);
                    let r = self.slots[slot].request.as_ref().unwrap();
                    let prompt_value = self.prefill_lane_value(
                        r,
                        GraphKind::Prefill,
                        work,
                        values[slot],
                    );
                    let (mut mask, mut expected) = score_decoders(slot_ns, batch - 1);
                    mask |= 1 << slot;
                    expected += prompt_value;
                    let rate = ValueRate::new(slot_ns, expected, age_price);
                    if best.is_none_or(|(best_slot, _, _, best_rate)| {
                        match rate.compare(best_rate) {
                            std::cmp::Ordering::Greater => true,
                            std::cmp::Ordering::Equal => slot < best_slot,
                            std::cmp::Ordering::Less => false,
                        }
                    }) {
                        best = Some((slot, mask, slot_ns, rate));
                    }
                }
                best
            } else {
                let mut best_value: Option<(usize, f64)> = None;
                for &(slot, work, _) in &prefill_slots[..prefill_count] {
                    let r = self.slots[slot].request.as_ref().unwrap();
                    let value = self.prefill_lane_value(
                        r,
                        GraphKind::Prefill,
                        work,
                        values[slot],
                    );
                    if best_value.is_none_or(|(_, best)| value > best) {
                        best_value = Some((slot, value));
                    }
                }
                best_value.map(|(slot, value)| {
                    let (mut mask, mut expected) = score_decoders(decode_ns, batch - 1);
                    mask |= 1 << slot;
                    expected += value;
                    (
                        slot,
                        mask,
                        decode_ns,
                        ValueRate::new(decode_ns, expected, age_price),
                    )
                })
            };
            if let Some((slot, mask, duration_ns, rate)) = best_prompt {
                output.push(Candidate {
                    host_lengths: None,
                    draft_tokens: 0,
                    packed_token_capacity: 0,
                    kind: GraphKind::Mixed,
                    mask,
                    batch,
                    capacity: width,
                    prefill_capacity: prefill,
                    prefill_slot: Some(slot),
                    work: 0,
                    duration_ns,
                    rate,
                    feedback: true,
                    cold_seed_prefill: false,
                });
            }
        }
    }

    pub(super) fn select_plan(&self) -> Option<ScheduledPlan> {
        let _checkpoint_selections = self.checkpoint_planning_scope();
        if self.submissions.len() >= 2
            || self.submissions.values().any(|s| s.blocks_following)
        {
            return None;
        }
        let window = self.window_remaining()?;
        let mut curves = CurveCache::new(false);
        let (values, age_price, log_scale) = self.lane_values_with_curves(window, &mut curves);
        self.select_plan_with_values_and_curves(&values, age_price, log_scale, false, &mut curves)
    }

    pub(super) fn select_plan_with_values(
        &self,
        values: &[LaneValue; REQUEST_LANES],
        age_price: f64,
        log_scale: f64,
        defer_empty_queue_check: bool,
    ) -> Option<ScheduledPlan> {
        let mut curves = CurveCache::new(false);
        self.select_plan_with_values_and_curves(
            values,
            age_price,
            log_scale,
            defer_empty_queue_check,
            &mut curves,
        )
    }

    fn select_plan_with_values_and_curves(
        &self,
        values: &[LaneValue; REQUEST_LANES],
        age_price: f64,
        log_scale: f64,
        defer_empty_queue_check: bool,
        curves: &mut CurveCache,
    ) -> Option<ScheduledPlan> {
        let mut candidates = self.candidates.borrow_mut();
        self.candidates_with_curves(&mut candidates, values, age_price, curves);
        let ordinary_count = self.prune_padding(&mut candidates);
        let compare = |a: &Candidate, b: &Candidate| self.compare_candidates(a, b);
        let ordinary = *candidates[..ordinary_count].iter().max_by(|a, b| compare(a, b))?;
        if self.is_unmeasured_candidate(ordinary) {
            return self.available_plan_inner(
                ordinary,
                values,
                age_price,
                log_scale,
                PlanOrigin::Discovery,
                defer_empty_queue_check,
                None,
            );
        }
        // An overdue first token outranks cost refresh and acceptance probes, not discovery.
        if self.ttft_interleave == 0 && let Some(r) = self.ttft_overdue().filter(|r| self.eligible(r)) {
            let slot = r.handle.slot as usize;
            let chunk = if self.policy.ttft_max_chunk == 0 { usize::MAX } else { self.policy.ttft_max_chunk };
            let mut forced = Vec::new();
            self.ttft_candidates(&mut forced, r, values, age_price, curves);
            let count = self.prune_padding(&mut forced);
            // Prompt tokens the round advances; fewest chunks first, then value rate.
            let progress = |c: &Candidate| {
                if c.mask & (1 << slot) == 0 { return None; }
                match c.kind {
                    GraphKind::Prefill | GraphKind::TerminalPrefill | GraphKind::ScoredPrefill => {
                        (c.capacity <= chunk).then_some(c.work)
                    }
                    GraphKind::Mixed => (c.prefill_slot == Some(slot) && c.prefill_capacity <= chunk)
                        .then(|| self.prefill_work(r, c.prefill_capacity)),
                    _ => Some(0),
                }
            };
            if let Some((_, forced)) = forced[..count].iter()
                .filter_map(|c| progress(c).map(|work| (work, c)))
                .max_by(|(x, a), (y, b)| x.cmp(y).then_with(|| compare(a, b))) {
                let max_prefill_capacity = (self.policy.ttft_max_chunk > 0).then_some(chunk);
                return self.available_plan_inner(
                    *forced,
                    values,
                    age_price,
                    log_scale,
                    PlanOrigin::Ordinary,
                    defer_empty_queue_check,
                    max_prefill_capacity,
                );
            }
        }
        if self.refresh_ready() {
            let has_deep_spec_candidate = candidates.iter().any(|candidate| {
                candidate.kind == GraphKind::Speculative
                    && self.active_spec_bin_for_mask(candidate.mask) == 1
            });
            let ordinary_spec_bin = (ordinary.kind == GraphKind::Speculative)
                .then(|| self.active_spec_bin_for_mask(ordinary.mask));
            let mut targets: Vec<_> = self
                .costs
                .stale_keys_for_refresh(has_deep_spec_candidate)
                .filter(|key| key.kind == GraphKind::Speculative || *key != ordinary.cost_key())
                .map(|key| {
                    (
                        self.costs
                            .refresh_order_for_refresh(key, has_deep_spec_candidate),
                        key,
                    )
                })
                .collect();
            targets.sort_by_key(|(order, _)| *order);
            let mut best: Option<(u64, cost::Key, Candidate)> = None;
            let mut choices = Vec::new();
            for (order, target) in targets {
                if best.is_some_and(|(best_order, _, _)| best_order < order) { break; }
                choices.clear();
                choices.extend(candidates.iter().copied().filter(|candidate| {
                    if candidate.cost_key() != target {
                        return false;
                    }
                    if candidate.kind == GraphKind::Speculative {
                        let bin = self.active_spec_bin_for_mask(candidate.mask);
                        if (candidate.cost_key() == ordinary.cost_key()
                            && Some(bin) == ordinary_spec_bin)
                            || self.costs.duration_for_spec_bin(target, bin).unwrap_or(0) == 0
                            || self.costs.is_fresh_for_spec_bin(target, bin)
                        {
                            return false;
                        }
                    }
                    if matches!(candidate.kind, GraphKind::Prefill | GraphKind::TerminalPrefill)
                        && candidate.batch == 1
                    {
                        let slot = bits(candidate.mask).next().unwrap();
                        let request = self.slots[slot].request.as_ref().unwrap();
                        let cut = self.checkpoint_cut(request);
                        let work = self.prefill_work_through(request, candidate.capacity, cut);
                        if self.resolve_prefill_kind(request, candidate.capacity, work, cut)
                            != candidate.kind
                            || (candidate.kind == GraphKind::Prefill
                                && self.prefill_requires_terminal_completion_for_age(
                                    request, cut, age_price,
                                ))
                        {
                            return false;
                        }
                    } else if candidate.kind.is_prefill() && candidate.batch >= 2 {
                        let non_terminal = self.is_non_terminal_prefill_step(
                            candidate.kind,
                            candidate.batch,
                            candidate.capacity,
                            candidate.packed_token_capacity,
                        );
                        let mut total_work = 0usize;
                        for slot in bits(candidate.mask) {
                            let request = self.slots[slot].request.as_ref().unwrap();
                            let cut = self.checkpoint_cut(request);
                            let work = self.prefill_work_through(request, candidate.capacity, cut);
                            let terminal_only = self
                                .prefill_requires_terminal_completion_for_age(
                                    request, cut, age_price,
                                );
                            if work == 0
                                || !self.packed_prefill_lane_compatible(
                                    request,
                                    candidate.kind,
                                    non_terminal,
                                    terminal_only,
                                    work,
                                    cut,
                                )
                            {
                                return false;
                            }
                            total_work += work;
                        }
                        if total_work > candidate.packed_token_capacity {
                            return false;
                        }
                    }
                    true
                }));
                if let Some(candidate) = choices.iter().copied().max_by(compare) {
                    if best.is_none_or(|(_, _, previous)| compare(&candidate, &previous).is_gt()) {
                        best = Some((order, target, candidate));
                    }
                }
            }
            if let Some((_, target, candidate)) = best {
                return self.available_plan_inner(
                    candidate,
                    values,
                    age_price,
                    log_scale,
                    PlanOrigin::RefreshStart(target),
                    defer_empty_queue_check,
                    None,
                );
            }
        }
        if self.refresh.acceptance_ready() && self.speculative_fixed_width.is_none() {
            if let Some(candidate) = self.acceptance_probe(ordinary, values, age_price) {
                return self.available_plan_inner(
                    candidate,
                    values,
                    age_price,
                    log_scale,
                    PlanOrigin::AcceptanceStart(ordinary.duration_ns),
                    defer_empty_queue_check,
                    None,
                );
            }
        }
        self.available_plan_inner(
            ordinary,
            values,
            age_price,
            log_scale,
            PlanOrigin::Ordinary,
            defer_empty_queue_check,
            None,
        )
    }

    fn compare_candidates(&self, a: &Candidate, b: &Candidate) -> std::cmp::Ordering {
        let last = |c: &Candidate| {
            bits(c.mask)
                .map(|s| self.slots[s].request.as_ref().unwrap().last_use.0 as u128)
                .sum::<u128>()
        };
        a.rate
            .compare(b.rate)
            .then(a.mask.count_ones().cmp(&b.mask.count_ones()))
            .then(last(b).cmp(&last(a)))
            .then(b.batch.cmp(&a.batch))
            .then(b.capacity.cmp(&a.capacity))
            .then(b.draft_tokens.cmp(&a.draft_tokens))
            .then_with(|| {
                if a.packed_token_capacity != 0 && b.packed_token_capacity != 0 {
                    b.packed_token_capacity.cmp(&a.packed_token_capacity)
                } else {
                    std::cmp::Ordering::Equal
                }
            })
            .then(b.prefill_capacity.cmp(&a.prefill_capacity))
            .then(b.mask.cmp(&a.mask))
    }

    /// Rounds that advance `r` itself: its prompt alone or as the mixed prompt row, or its
    /// lifecycle step batched with peers in the same phase.
    pub(super) fn ttft_candidates(
        &self,
        output: &mut Vec<Candidate>,
        r: &LiveRequest,
        values: &[LaneValue; REQUEST_LANES],
        age_price: f64,
        curves: &mut CurveCache,
    ) {
        let slot = r.handle.slot as usize;
        let Some(kind) = self.request_kind(r) else { return };
        let discovery = self.costs.prefill_discovery_availability();
        let mut prefill_plans = [PrefillSlotPlan::default(); REQUEST_LANES];
        let mut cover_cache = PrefillCoverCache::default();
        if kind.is_prefill() {
            let max_chunk = if self.policy.ttft_max_chunk == 0 {
                usize::MAX
            } else {
                self.policy.ttft_max_chunk
            };
            self.mixed_candidates_with_curves(output, values, age_price, false, Some(slot), curves);
            for &capacity in self.prefill_catalog(kind) {
                if capacity > max_chunk {
                    continue;
                }
                self.add_prefill_candidate(
                    output,
                    kind,
                    capacity,
                    1 << slot,
                    values,
                    age_price,
                    discovery,
                    &mut prefill_plans,
                    &mut cover_cache,
                );
            }
            if kind == GraphKind::Prefill {
                for &capacity in &self.terminal_prefill_catalog {
                    if capacity > max_chunk {
                        continue;
                    }
                    self.add_prefill_candidate(
                        output,
                        GraphKind::TerminalPrefill,
                        capacity,
                        1 << slot,
                        values,
                        age_price,
                        discovery,
                        &mut prefill_plans,
                        &mut cover_cache,
                    );
                }
            }
        } else if kind == GraphKind::Vision {
            for &capacity in &self.capabilities.vision.patch_capacities {
                self.add_candidate(output, kind, 1, capacity, 1 << slot, values, age_price, discovery, curves);
            }
        } else if kind == GraphKind::AudioEncode {
            self.add_candidate(output, kind, 1, 1, 1 << slot, values, age_price, discovery, curves);
        } else {
            let mask = self
                .slots
                .iter()
                .enumerate()
                .filter(|(_, entry)| {
                    entry
                        .request
                        .as_ref()
                        .is_some_and(|peer| self.eligible(peer) && self.request_kind(peer) == Some(kind))
                })
                .fold(0u64, |mask, (peer, _)| mask | 1 << peer);
            for &batch in self.costs.batches(kind) {
                self.add_candidate(output, kind, batch, 1, mask, values, age_price, discovery, curves);
            }
        }
    }

    /// The request the guard protects among those past the TTFT target that have not produced
    /// their first token: the oldest, or under `TtftOrder::Shortest` the one with the fewest
    /// remaining prompt chunks unless a guarded round is owed to the oldest.
    pub(super) fn ttft_overdue(&self) -> Option<&LiveRequest> {
        if self.policy.ttft_order == TtftOrder::Oldest || self.ttft_owe_oldest {
            return self.ttft_oldest_overdue();
        }
        self.ttft_overdue_requests()
            .min_by_key(|r| (self.ttft_remaining_chunks(r), r.accounting.arrival_ns, r.admission_order))
    }

    /// The oldest request past the TTFT target that has not produced its first token.
    pub(super) fn ttft_oldest_overdue(&self) -> Option<&LiveRequest> {
        self.ttft_overdue_requests()
            .min_by_key(|r| (r.accounting.arrival_ns, r.admission_order))
    }

    fn ttft_overdue_requests(&self) -> impl Iterator<Item = &LiveRequest> {
        let target = (self.policy.ttft_target_ms * 1e6) as u64;
        self.slots
            .iter()
            .filter_map(|s| s.request.as_ref())
            .filter(move |_| self.policy.ttft_target_ms > 0.0)
            .filter(move |r| {
                awaiting_first_token(r)
                    && self.request_kind(r).is_some()
                    && self.now_ns.saturating_sub(r.accounting.arrival_ns) >= target
            })
    }

    /// Prefill chunks of the scheduler's chunk size left before `r`'s prompt is consumed; a
    /// cached or restored prefix counts as consumed.
    pub(super) fn ttft_remaining_chunks(&self, r: &LiveRequest) -> u64 {
        (r.prompt_tokens as u64)
            .saturating_sub(Self::prefill_cursor(r) as u64)
            .div_ceil(self.limits.prefill_chunk_size.max(1) as u64)
    }

    /// Rounds other work may take before the overdue request is forced again: refilled by a
    /// prompt or image chunk of it, kept by its lifecycle steps, spent by any other round, and
    /// cleared when nothing is overdue. Under `TtftOrder::Shortest` a prompt or image chunk of
    /// a protected request other than the oldest overdue one owes the next guarded round to the
    /// oldest; a chunk of the oldest repays it.
    pub(super) fn note_ttft_round(&mut self, step: &ScheduledStep) {
        if self.policy.ttft_target_ms <= 0.0 {
            return;
        }
        let Some(overdue) = self.ttft_overdue().map(|r| r.handle) else {
            self.ttft_interleave = 0;
            self.ttft_owe_oldest = false;
            return;
        };
        let role = step
            .lanes
            .iter()
            .position(|lane| lane.request == overdue)
            .map(|row| step.lane_kind(row));
        let chunk = matches!(role, Some(kind) if kind.is_prefill() || kind == GraphKind::Vision);
        self.ttft_interleave = match role {
            _ if chunk => self.policy.ttft_decode_interleave,
            Some(GraphKind::Decode | GraphKind::Speculative) | None => {
                self.ttft_interleave.saturating_sub(1)
            }
            Some(_) => self.ttft_interleave,
        };
        if chunk && self.policy.ttft_order == TtftOrder::Shortest {
            self.ttft_owe_oldest = self.ttft_oldest_overdue().map(|r| r.handle) != Some(overdue);
        }
    }

    #[cfg(test)]
    pub(super) fn available_plan(
        &self,
        candidate: Candidate,
        values: &[LaneValue; REQUEST_LANES],
        age_price: f64,
        log_scale: f64,
        origin: PlanOrigin,
    ) -> Option<ScheduledPlan> {
        self.available_plan_inner(candidate, values, age_price, log_scale, origin, false, None)
    }

    fn available_plan_inner(
        &self,
        mut candidate: Candidate,
        values: &[LaneValue; REQUEST_LANES],
        age_price: f64,
        log_scale: f64,
        mut origin: PlanOrigin,
        defer_empty_queue_check: bool,
        max_prefill_capacity: Option<usize>,
    ) -> Option<ScheduledPlan> {
        if ((candidate.kind.is_prefill() && candidate.batch == 1)
            || candidate.prefill_slot.is_some())
            && matches!(origin, PlanOrigin::Ordinary | PlanOrigin::Discovery)
        {
            let slot = candidate.prefill_slot.unwrap_or_else(|| bits(candidate.mask).next().unwrap());
            let request = self.slots[slot].request.as_ref().unwrap();
            let (capacity, work) = if candidate.kind == GraphKind::Mixed {
                (candidate.prefill_capacity, self.prefill_work(request, candidate.prefill_capacity))
            } else {
                (candidate.capacity, candidate.work)
            };
            let cut = self.checkpoint_cut(request);
            let actual_work = self.prefill_work_through(request, capacity, cut);
            let kind_changed = candidate.kind != GraphKind::Mixed
                && (self.resolve_prefill_kind(request, capacity, actual_work, cut) != candidate.kind
                    || (candidate.kind == GraphKind::Prefill
                        && self.prefill_requires_terminal_completion_for_age(
                            request, cut, age_price,
                        )));
            if actual_work != work || kind_changed {
                if let Some(resized) = self.resize_prefill(
                    candidate,
                    request,
                    cut,
                    values,
                    age_price,
                    max_prefill_capacity,
                ) {
                    candidate = resized;
                    origin = if candidate.duration_ns == 0 {
                        PlanOrigin::Discovery
                    } else {
                        PlanOrigin::Ordinary
                    };
                }
            }
        } else if candidate.kind.is_prefill() && candidate.batch >= 2 {
            let non_terminal = self.is_non_terminal_prefill_step(
                candidate.kind,
                candidate.batch,
                candidate.capacity,
                candidate.packed_token_capacity,
            );
            let host = candidate.host_lengths.unwrap_or([0; REQUEST_LANES]);
            let mut changed = false;
            let mut compatible = true;
            let mut new_lengths = [0usize; REQUEST_LANES];
            let mut new_work = 0usize;
            let mut new_value = 0.0f64;
            for slot in bits(candidate.mask) {
                let request = self.slots[slot].request.as_ref().unwrap();
                let cut = self.checkpoint_cut(request);
                let actual_work = self.prefill_work_through(request, candidate.capacity, cut);
                let terminal_only =
                    self.prefill_requires_terminal_completion_for_age(request, cut, age_price);
                if actual_work != host[slot] {
                    changed = true;
                }
                if actual_work == 0
                    || !self.packed_prefill_lane_compatible(
                        request,
                        candidate.kind,
                        non_terminal,
                        terminal_only,
                        actual_work,
                        cut,
                    )
                {
                    compatible = false;
                }
                new_lengths[slot] = actual_work;
                new_work += actual_work;
                new_value +=
                    self.prefill_lane_value(request, candidate.kind, actual_work, values[slot]);
            }
            let fits_packed = compatible && new_work <= candidate.packed_token_capacity;
            if matches!(origin, PlanOrigin::Ordinary | PlanOrigin::Discovery) {
                if changed || !fits_packed {
                    if let Some(resized) =
                        self.resize_packed_prefill(candidate, values, age_price)
                    {
                        candidate = resized;
                        origin = if self.is_unmeasured_candidate(candidate) {
                            PlanOrigin::Discovery
                        } else {
                            PlanOrigin::Ordinary
                        };
                    } else if !fits_packed {
                        return None;
                    }
                }
            } else if !fits_packed {
                return None;
            } else if changed {
                candidate.host_lengths = Some(new_lengths);
                candidate.work = new_work;
                candidate.rate = ValueRate::new(candidate.duration_ns, new_value, age_price);
            }
        }
        let plan = self.materialize(candidate, log_scale, origin);
        // A winning operation that requires an empty queue drains the queue instead
        // of yielding to lower-value work that would keep its execution window occupied.
        if self.checkpoint_anchor_waiting(&plan.checkpoint_plans)
            || (!defer_empty_queue_check
                && self.plan_requires_empty_queue(&plan)
                && !self.submissions.is_empty())
        {
            return None;
        }
        Some(plan)
    }

    fn resize_packed_prefill(
        &self,
        candidate: Candidate,
        values: &[LaneValue; REQUEST_LANES],
        age_price: f64,
    ) -> Option<Candidate> {
        let mut quoted_plans = [PrefillSlotPlan::default(); REQUEST_LANES];
        for (slot, entry) in self.slots.iter().enumerate() {
            let Some(request) = entry.request.as_ref() else {
                continue;
            };
            if !self.eligible(request)
                || self.request_kind(request) != Some(GraphKind::Prefill)
                || !Self::is_text_only_prefill_request(request)
            {
                continue;
            }
            let cut = self.checkpoint_cut(request);
            quoted_plans[slot] = PrefillSlotPlan {
                ready: true,
                cut,
                terminal_only: self.prefill_requires_terminal_completion_for_age(
                    request, cut, age_price,
                ),
                fit: None,
            };
        }
        let discovery = self.costs.prefill_discovery_availability();
        let mut solo = Vec::new();
        let mut cover_cache = PrefillCoverCache::default();
        for kind in [GraphKind::Prefill, GraphKind::TerminalPrefill] {
            for &capacity in self.prefill_catalog(kind) {
                self.add_prefill_candidate(
                    &mut solo,
                    kind,
                    capacity,
                    candidate.mask,
                    values,
                    age_price,
                    discovery,
                    &mut quoted_plans,
                    &mut cover_cache,
                );
            }
        }
        let min_solo_seed = solo
            .iter()
            .filter(|c| {
                c.cold_seed_prefill
                    && c.batch == 1
                    && matches!(c.kind, GraphKind::Prefill | GraphKind::TerminalPrefill)
            })
            .map(|c| c.capacity)
            .min();
        let mut rebuilt = Vec::new();
        self.packed_prefill_candidates(
            &mut rebuilt,
            values,
            age_price,
            discovery,
            min_solo_seed,
            &mut quoted_plans,
        );
        let retained = self.prune_padding(&mut rebuilt);
        if let Some(best) = rebuilt[..retained]
            .iter()
            .copied()
            .max_by(|a, b| self.compare_candidates(a, b))
        {
            return Some(best);
        }
        let solo_retained = self.prune_padding(&mut solo);
        solo[..solo_retained]
            .iter()
            .copied()
            .max_by(|a, b| self.compare_candidates(a, b))
    }

    fn resize_prefill(
        &self,
        mut candidate: Candidate,
        request: &LiveRequest,
        cut: Option<usize>,
        values: &[LaneValue; REQUEST_LANES],
        age_price: f64,
        max_prefill_capacity: Option<usize>,
    ) -> Option<Candidate> {
        let mixed = candidate.kind == GraphKind::Mixed;
        let (kind, capacity, prefill, work) = if mixed {
            let catalog = self.mixed_catalog.iter()
                .filter(|&&(batch, width, _)| batch == candidate.batch && width == candidate.capacity)
                .map(|&(_, _, prefill)| prefill)
                .filter(|&prefill| {
                    max_prefill_capacity.is_none_or(|cap| prefill <= cap)
                        && bits(candidate.mask).all(|slot| {
                            self.mixed_allows_request(
                                self.slots[slot].request.as_ref().unwrap(),
                                candidate.batch,
                                candidate.capacity,
                                prefill,
                            )
                        })
                });
            let max_prefill = if age_price > 0.0 {
                candidate.prefill_capacity.min(catalog.clone().max()?)
            } else {
                catalog.clone().max()?
            };
            let work = self.prefill_work_through(request, max_prefill, cut);
            let prefill = catalog.filter(|&capacity| capacity >= work).min()?;
            (candidate.kind, candidate.capacity, prefill, work)
        } else {
            let terminal_only =
                self.prefill_requires_terminal_completion_for_age(request, cut, age_price);
            let catalog = self.prefill_catalog_for_terminal(
                request.prefill_kind(),
                terminal_only || request.deferred_prefill,
            );
            let ceiling = catalog
                .iter()
                .copied()
                .filter(|&capacity| max_prefill_capacity.is_none_or(|cap| capacity <= cap))
                .last()?;
            let max_capacity = if age_price > 0.0 && !terminal_only {
                candidate.capacity.min(ceiling)
            } else {
                ceiling
            };
            let work = self.prefill_work_through(request, max_capacity, cut);
            let capacity = *catalog.iter().find(|&&capacity| {
                max_prefill_capacity.is_none_or(|cap| capacity <= cap) && capacity >= work
            })?;
            let kind = self.resolve_prefill_kind(request, capacity, work, cut);
            (kind, capacity, 0, work)
        };
        let duration_ns = if mixed {
            self.costs.mixed_duration(
                candidate.batch,
                capacity,
                prefill,
                work,
                request.scheduled_consumed,
            )?
        } else {
            self.costs.prefill_duration(kind, capacity, work, request.scheduled_consumed)?
        };
        candidate.kind = kind;
        candidate.capacity = capacity;
        candidate.prefill_capacity = prefill;
        candidate.work = work;
        candidate.duration_ns = duration_ns;
        candidate.feedback = !kind.pipelines();
        candidate.cold_seed_prefill = candidate.cold_seed_prefill && !mixed && duration_ns == 0;
        let slot = request.handle.slot as usize;
        let kind = if mixed { GraphKind::Prefill } else { candidate.kind };
        let mut expected = self.prefill_lane_value(request, kind, work, values[slot]);
        if mixed {
            let decode = if self.speculative_widths.is_empty() { GraphKind::Decode } else { GraphKind::Speculative };
            expected += bits(candidate.mask & !(1 << slot)).map(|slot| {
                let r = self.slots[slot].request.as_ref().unwrap();
                let tokens = self.lane_tokens(r, decode, candidate.capacity);
                values[slot].decode(
                    self.expected_speculative_tokens(r, candidate.batch, tokens),
                    duration_ns as f64 / 1e6,
                )
            }).sum::<f64>();
        }
        candidate.rate = ValueRate::new(duration_ns, expected, age_price);
        Some(candidate)
    }

    fn materialize(
        &self,
        candidate: Candidate,
        log_scale: f64,
        origin: PlanOrigin,
    ) -> ScheduledPlan {
        let lengths = (candidate.packed_token_capacity != 0).then(||
            candidate.host_lengths.unwrap_or_else(||
                self.round_lengths_optimistic(candidate.mask, candidate.batch, candidate.draft_tokens,
                    candidate.capacity, candidate.packed_token_capacity, origin.is_acceptance())));
        let mut lanes = Vec::with_capacity(candidate.mask.count_ones() as usize);
        let mut epochs = Vec::with_capacity(lanes.capacity());
        for slot in bits(candidate.mask) {
            let r = self.slots[slot].request.as_ref().unwrap();
            let kind = if candidate.kind != GraphKind::Mixed {
                candidate.kind
            } else if candidate.prefill_slot == Some(slot) {
                GraphKind::Prefill
            } else if self.speculative_widths.is_empty() {
                GraphKind::Decode
            } else {
                GraphKind::Speculative
            };
            epochs.push(r.epoch);
            lanes.push(ScheduledLane {
                request: r.handle,
                start_position: r.scheduled_consumed,
                tokens: if let Some(ref host) = lengths {
                    host[slot]
                } else if kind.is_prefill() {
                    let capacity = if candidate.kind == GraphKind::Mixed {
                        candidate.prefill_capacity
                    } else {
                        candidate.capacity
                    };
                    let cut = self.checkpoint_cut(r);
                    self.prefill_work_through(r, capacity, cut)
                } else {
                    self.lane_tokens(r, kind, candidate.capacity)
                },
            });
        }
        let selected_spec_bin = if candidate.kind == GraphKind::Speculative {
            let bin = self.active_spec_bin_for_mask(candidate.mask);
            debug_assert_eq!(
                candidate.duration_ns,
                self.costs
                    .duration_for_spec_bin(candidate.cost_key(), bin)
                    .unwrap_or(0),
                "speculative candidate duration must match its cohort's context bin"
            );
            bin
        } else {
            0
        };
        let mut plan = ScheduledPlan {
            checkpoint_plans: Vec::new(),
            cold_seed_prefill: candidate.cold_seed_prefill && origin == PlanOrigin::Discovery,
            origin,
            selected_cost: self.selected_cost_for_spec_bin(candidate.cost_key(), selected_spec_bin),
            owner: self.plan_owner.clone(),
            epochs,
            estimated_duration_ns: candidate.duration_ns,
            rate: candidate.rate,
            selection_value_rate: candidate.rate.score,
            selection_log_scale: log_scale,
            step: ScheduledStep { draft_tokens: candidate.draft_tokens, packed_token_capacity: candidate.packed_token_capacity,
                kind: candidate.kind,
                batch_capacity: candidate.batch,
                token_capacity: candidate.capacity,
                mixed: (candidate.kind == GraphKind::Mixed).then(|| MixedStep {
                    prefill_capacity: candidate.prefill_capacity,
                    prefill_row: candidate
                        .prefill_slot
                        .map(|s| (candidate.mask & ((1u64 << s) - 1)).count_ones() as usize),
                    speculative: !self.speculative_widths.is_empty(),
                }),
                lanes,
                requires_feedback: candidate.feedback,
            },
        };
        plan.checkpoint_plans = self.plan_checkpoints(&plan.step);
        plan.step.requires_feedback = self.plan_requires_feedback(&plan);
        plan
    }

    #[cfg(test)]
    pub(crate) fn phase_plan(
        &self,
        kind: GraphKind,
        request: Option<RequestHandle>,
    ) -> ScheduledPlan {
        let _checkpoint_selections = self.checkpoint_planning_scope();
        let (values, age_price, scale) = self.lane_values(0);
        let expected = if kind == GraphKind::TerminalPrefill {
            GraphKind::Prefill
        } else {
            kind
        };
        let mask = self
            .slots
            .iter()
            .enumerate()
            .filter_map(|(slot, entry)| {
                entry
                    .request
                    .as_ref()
                    .filter(|r| {
                        self.eligible(r)
                            && self.request_kind(r) == Some(expected)
                            && request.is_none_or(|h| h == r.handle)
                    })
                    .map(|_| 1u64 << slot)
            })
            .fold(0, |a, b| a | b);
        let mut candidates = Vec::new();
        let discovery = cost::PrefillDiscoveryAvailability::default();
        if kind.is_prefill() {
            let mut prefill_plans = [PrefillSlotPlan::default(); REQUEST_LANES];
            let mut cover_cache = PrefillCoverCache::default();
            for &capacity in self.prefill_catalog(kind) {
                self.add_prefill_candidate(
                    &mut candidates, kind, capacity, mask, &values, age_price, discovery,
                    &mut prefill_plans, &mut cover_cache,
                );
            }
        } else if kind == GraphKind::AudioEncode {
            let mut curves = CurveCache::new(false);
            self.add_candidate(
                &mut candidates, kind, 1, 1, mask, &values, age_price, discovery, &mut curves,
            );
        } else {
            let mut curves = CurveCache::new(false);
            for &batch in self.costs.batches(kind) {
                self.add_candidate(
                    &mut candidates, kind, batch, 1, mask, &values, age_price, discovery, &mut curves,
                );
            }
        }
        let candidate = *candidates
            .iter()
            .max_by(|a, b| {
                a.rate
                    .compare(b.rate)
                    .then(a.mask.count_ones().cmp(&b.mask.count_ones()))
                    .then(b.batch.cmp(&a.batch))
            })
            .expect("requested lifecycle operation must be feasible");
        let origin = if self.is_unmeasured_candidate(candidate) { PlanOrigin::Discovery } else { PlanOrigin::Ordinary };
        self.materialize(candidate, scale, origin)
    }
}

/// Admitted and still before its first output token, excluding terminal cleanup.
pub(super) fn awaiting_first_token(request: &LiveRequest) -> bool {
    request.generated_tokens == 0
        && !request.prefill_only
        && matches!(
            request.phase,
            RequestPhase::Initialize
                | RequestPhase::Restore
                | RequestPhase::Vision
                | RequestPhase::AudioEncode
                | RequestPhase::Prefill
                | RequestPhase::Resume
                | RequestPhase::Snapshot
        )
        && !terminal_cleanup(request)
}

pub(super) fn terminal_cleanup(request: &LiveRequest) -> bool {
    request.phase == RequestPhase::Snapshot
        && request.boundary_capture.is_none_or(|capture| {
            matches!(
                capture.resume,
                RequestPhase::Snapshot | RequestPhase::Finishing
            )
        })
}

pub(super) fn bits(mut mask: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if mask == 0 {
            return None;
        }
        let slot = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        Some(slot)
    })
}

pub(super) fn scratch() -> std::cell::RefCell<Vec<Candidate>> {
    std::cell::RefCell::new(Vec::new())
}
