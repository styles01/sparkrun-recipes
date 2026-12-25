/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;
use super::{policy::Candidate, utility::ValueRate};
use crate::execution::{ExecutionTiming, SamplingMode, TokenVector};

const MS: u64 = 1_000_000;

#[path = "planning_tests.rs"]
mod planning_tests;

#[test]
fn padding_pruning_keeps_three_requests_on_batch_four_and_two_requests_on_batch_two() {
    let mut s = engine(8, false);
    let handles = (0..3).map(|id| add(&mut s, id, 64, 4096)).collect::<Vec<_>>();
    for handle in handles {
        let request = s.request_mut(handle).unwrap();
        request.phase = RequestPhase::Decode;
        request.consumed_tokens = 64;
        request.scheduled_consumed = 64;
        request.generated_tokens = 1;
    }
    let (values, age, _) = s.lane_values(s.window_remaining().unwrap());
    let mut candidates = Vec::new();
    s.candidates(&mut candidates, &values, age);
    assert!(candidates.iter().any(|c| c.kind == GraphKind::Decode && c.batch == 8 && c.mask.count_ones() == 3));
    let count = s.prune_padding(&mut candidates);
    candidates.truncate(count);
    assert!(candidates.iter().any(|c| c.kind == GraphKind::Decode && c.batch == 4 && c.mask.count_ones() == 3));
    assert!(candidates.iter().any(|c| c.kind == GraphKind::Decode && c.batch == 2 && c.mask.count_ones() == 2));
    assert!(!candidates.iter().any(|c| c.kind == GraphKind::Decode && c.batch == 8));
}

#[test]
fn faster_padded_estimates_do_not_displace_equivalent_unpadded_work() {
    let mut s = engine(8, false);
    let h = add(&mut s, 1, 64, 128);
    ready(&mut s, &[h]);
    set_cost(&mut s, GraphKind::Decode, 1, 1, 10 * MS);
    for batch in [2, 4, 8] {
        set_cost(&mut s, GraphKind::Decode, batch, 1, MS);
    }
    let plan = s.plan().unwrap();
    assert_eq!((plan.kind, plan.batch_capacity, plan.lanes.len()), (GraphKind::Decode, 1, 1));
}

#[test]
fn equal_counts_from_different_cohorts_and_different_logical_prefixes_are_not_pruned() {
    let mut s = engine(4, true);
    let handles = (0..2).map(|id| add(&mut s, id, 64, 128)).collect::<Vec<_>>();
    ready(&mut s, &handles);
    let candidate = Candidate { host_lengths: None, draft_tokens: 0, kind: GraphKind::Speculative, mask: 1 << handles[0].slot,
        batch: 1, capacity: 1, packed_token_capacity: 1, prefill_capacity: 0, prefill_slot: None,
        work: 0, duration_ns: MS, rate: ValueRate::new(MS, 1.0, 0.0), feedback: true, cold_seed_prefill: false,
        };
    assert!(!s.dominates_padding(candidate, Candidate { batch: 4, capacity: 4, draft_tokens: 3, packed_token_capacity: 16, ..candidate }));
    assert!(!s.dominates_padding(candidate, Candidate { batch: 4, packed_token_capacity: 4, mask: 1 << handles[1].slot, ..candidate }));
}

#[test]
fn tight_batch_prunes_wider_padded_ragged_speculative_shapes_for_active_cohort() {
    // Disjoint ragged token grids across batch buckets (B=4 P=[5,8,13,20,32] vs wider padded
    // B=8 P=[9,11,14,18,24,31,64]): a 4-request cohort must stay on tight B=4 even if a wider
    // padded batch reports a faster duration at an intermediate P=11.
    let mut s = engine(8, true);
    let b4_shapes = [5usize, 8, 13, 20, 32];
    let b8_shapes = [9usize, 11, 14, 18, 24, 31, 64];
    let mut graphs = super::tests::duration_graphs(8);
    graphs.retain(|g| !(g.kind == GraphKind::Speculative && g.token_capacity > 1));
    for g in &mut graphs {
        if g.kind == GraphKind::Speculative {
            g.estimated_duration_ns = 10 * MS;
        }
    }
    let mut allocations = Vec::new();
    for &p in &b4_shapes {
        allocations.push((4, 7, 8, p, crate::execution::PrefixAllocation::Gpu));
        graphs.push(crate::execution::GraphDescriptor {
            tuned_bindings: vec![],
            confidence_width: 7,
            draft_tokens: 7,
            packed_token_capacity: p,
            name: format!("packed-speculative4x8-drafts7-tokens{p}"),
            kind: GraphKind::Speculative,
            sampling_mode: SamplingMode::General,
            handle: 1,
            batch_capacity: 4,
            token_capacity: 8,
            prefill_capacity: 0,
            estimated_duration_ns: 11 * MS,
            input_bindings: vec![],
            output_bindings: vec![],
            grammar_delivery: false,
        });
    }
    for &p in &b8_shapes {
        allocations.push((8, 7, 8, p, crate::execution::PrefixAllocation::Gpu));
        graphs.push(crate::execution::GraphDescriptor {
            tuned_bindings: vec![],
            confidence_width: 7,
            draft_tokens: 7,
            packed_token_capacity: p,
            name: format!("packed-speculative8x8-drafts7-tokens{p}"),
            kind: GraphKind::Speculative,
            sampling_mode: SamplingMode::General,
            handle: 1,
            batch_capacity: 8,
            token_capacity: 8,
            prefill_capacity: 0,
            // Deliberately faster than B=4 to prove pruning blocks padded batch leakage.
            estimated_duration_ns: if p == 11 { 7 * MS } else { 10 * MS },
            input_bindings: vec![],
            output_bindings: vec![],
            grammar_delivery: false,
        });
    }
    s.capabilities.speculative_allocations = allocations;
    s.measured_graph_durations(&graphs).unwrap();
    s.enable_speculation(&[1, 8]).unwrap();

    let handles = (0..4).map(|id| add(&mut s, id, 64, 4096)).collect::<Vec<_>>();
    ready(&mut s, &handles);

    let (values, age, _) = s.lane_values(s.window_remaining().unwrap());
    let mut candidates = Vec::new();
    s.candidates(&mut candidates, &values, age);
    assert!(
        candidates.iter().any(|c| c.kind == GraphKind::Speculative && c.batch == 8 && c.packed_token_capacity == 11),
        "setup must expose padded B=8 P=11 candidate before pruning"
    );
    let count = s.prune_padding(&mut candidates);
    let retained = &candidates[..count];
    assert!(
        retained.iter().any(|c| c.kind == GraphKind::Speculative && c.batch == 4 && c.packed_token_capacity == 13),
        "tight B=4 ragged shapes must survive pruning"
    );
    assert!(
        !retained.iter().any(|c| c.kind == GraphKind::Speculative && c.batch == 8 && c.capacity == 8),
        "wider padded B=8 must be pruned for C=4 when tight B=4 covers full target token capacity"
    );

    let plan = s.plan().unwrap();
    assert_eq!(plan.kind, GraphKind::Speculative);
    assert_eq!(plan.token_capacity, 8, "C=4 must select speculative W=8 ragged shape");
    assert_eq!(plan.batch_capacity, 4, "C=4 must select tight B=4, never padded B=8");
    assert_eq!(plan.lanes.len(), 4);

    // Negative check: when C=6 exceeds B=4, B=8 is no longer padded relative to B=4 and is selected.
    let more = (4..6).map(|id| add(&mut s, id, 64, 4096)).collect::<Vec<_>>();
    ready(&mut s, &more);
    let plan6 = s.plan().unwrap();
    assert_eq!(plan6.kind, GraphKind::Speculative);
    assert_eq!(plan6.token_capacity, 8, "C=6 must select speculative W=8 ragged shape");
    assert_eq!(plan6.batch_capacity, 8, "C=6 exceeds B=4 and must be allowed to select B=8");
    assert_eq!(plan6.lanes.len(), 6);
}

#[test]
fn wider_speculative_batch_is_retained_when_tighter_batch_lacks_token_capacity() {
    let mut s = engine(8, true);
    let mut graphs = super::tests::duration_graphs(8);
    graphs.retain(|g| !(g.kind == GraphKind::Speculative && g.token_capacity > 1));
    for g in &mut graphs {
        if g.kind == GraphKind::Speculative {
            g.estimated_duration_ns = 10 * MS;
        }
    }
    s.capabilities.speculative_allocations = vec![
        (4, 7, 8, 12, crate::execution::PrefixAllocation::Gpu),
        (8, 7, 8, 28, crate::execution::PrefixAllocation::Gpu),
    ];
    for &(b, p, ns) in &[(4usize, 12usize, 10 * MS), (8, 28, 11 * MS)] {
        graphs.push(crate::execution::GraphDescriptor {
            tuned_bindings: vec![],
            confidence_width: 7,
            draft_tokens: 7,
            packed_token_capacity: p,
            name: format!("packed-speculative{b}x8-drafts7-tokens{p}"),
            kind: GraphKind::Speculative,
            sampling_mode: SamplingMode::General,
            handle: 1,
            batch_capacity: b,
            token_capacity: 8,
            prefill_capacity: 0,
            estimated_duration_ns: ns,
            input_bindings: vec![],
            output_bindings: vec![],
            grammar_delivery: false,
        });
    }
    s.measured_graph_durations(&graphs).unwrap();
    s.enable_speculation(&[1, 8]).unwrap();

    let handles = (0..4).map(|id| add(&mut s, id, 64, 4096)).collect::<Vec<_>>();
    ready(&mut s, &handles);

    let (values, age, _) = s.lane_values(s.window_remaining().unwrap());
    let mut candidates = Vec::new();
    s.candidates(&mut candidates, &values, age);
    let count = s.prune_padding(&mut candidates);
    let retained = &candidates[..count];
    assert!(
        retained.iter().any(|c| c.kind == GraphKind::Speculative && c.batch == 8 && c.packed_token_capacity == 28),
        "B=8 P=28 must remain available when B=4 only offers P=12 < 28"
    );
}

#[test]
fn prune_padding_gpu_ragged_requires_surviving_witness_covering_cohort() {
    let mut s = engine(8, true);
    let mut graphs = super::tests::duration_graphs(8);
    graphs.retain(|g| !(g.kind == GraphKind::Speculative && g.token_capacity > 1));
    s.capabilities.speculative_allocations = vec![
        (2, 7, 8, 12, crate::execution::PrefixAllocation::Gpu),
        (4, 7, 8, 12, crate::execution::PrefixAllocation::Gpu),
        (8, 7, 8, 12, crate::execution::PrefixAllocation::Gpu),
    ];
    for &(b, ns) in &[(2usize, 6_500_000u64), (4, 5 * MS), (8, 6 * MS)] {
        graphs.push(crate::execution::GraphDescriptor {
            tuned_bindings: vec![],
            confidence_width: 7,
            draft_tokens: 7,
            packed_token_capacity: 12,
            name: format!("packed-speculative{b}x8-drafts7-tokens12"),
            kind: GraphKind::Speculative,
            sampling_mode: SamplingMode::General,
            handle: 1,
            batch_capacity: b,
            token_capacity: 8,
            prefill_capacity: 0,
            estimated_duration_ns: ns,
            input_bindings: vec![],
            output_bindings: vec![],
            grammar_delivery: false,
        });
    }
    s.measured_graph_durations(&graphs).unwrap();
    s.enable_speculation(&[1, 8]).unwrap();

    let handles = (0..4).map(|id| add(&mut s, id, 64, 4096)).collect::<Vec<_>>();
    ready(&mut s, &handles);
    let m01 = (1u64 << handles[0].slot) | (1u64 << handles[1].slot);
    let m012 = m01 | (1u64 << handles[2].slot);
    let m0123 = m012 | (1u64 << handles[3].slot);
    let m2 = 1u64 << handles[2].slot;

    let make = |batch, mask| Candidate {
        kind: GraphKind::Speculative,
        batch,
        capacity: 8,
        prefill_capacity: 0,
        draft_tokens: 7,
        packed_token_capacity: 12,
        prefill_slot: None,
        mask,
        host_lengths: None,
        work: 0,
        duration_ns: 6 * MS,
        feedback: false,
        cold_seed_prefill: false,
        rate: ValueRate::new(6 * MS, 10.0, 0.0),
    };

    // Dead-witness chain S2 -> S4 -> S8: S4 is dominated by S2 on {0,1} and must not prune S8 on
    // {0,1,2} because no surviving tighter batch covers {0,1,2}.
    let mut chain = vec![make(2, m01), make(4, m01), make(8, m012)];
    let count = s.prune_padding(&mut chain);
    let retained = &chain[..count];
    assert!(retained.iter().any(|c| c.batch == 2 && c.mask == m01));
    assert!(!retained.iter().any(|c| c.batch == 4), "S4 must be pruned by S2");
    assert!(
        retained.iter().any(|c| c.batch == 8 && c.mask == m012),
        "S8 must survive when only already-dominated S4 has batch >= 3"
    );

    // Disjoint masks: a tighter batch on {2} must not prune a wider batch on {0,1}.
    let mut disjoint = vec![make(4, m2), make(8, m01)];
    let count = s.prune_padding(&mut disjoint);
    let retained = &disjoint[..count];
    assert!(retained.iter().any(|c| c.batch == 4 && c.mask == m2));
    assert!(
        retained.iter().any(|c| c.batch == 8 && c.mask == m01),
        "disjoint tighter batch must not prune wider cohort"
    );

    // Superset cohort: a surviving tighter batch covering {0,1,2,3} still prunes B=8 on {0,1,2}.
    let mut superset = vec![make(4, m0123), make(8, m012)];
    let count = s.prune_padding(&mut superset);
    let retained = &superset[..count];
    assert!(retained.iter().any(|c| c.batch == 4 && c.mask == m0123));
    assert!(
        !retained.iter().any(|c| c.batch == 8 && c.mask == m012),
        "surviving tighter batch covering candidate mask must prune wider padded batch"
    );
}

#[test]
fn prefill_keeps_candidate_without_resized_duration() {
    let mut s = engine(1, false);
    s.prefill_graphs(&[128, 256, 512]).unwrap();
    let mut graphs = super::tests::duration_graphs(1);
    graphs.retain(|graph| graph.kind != GraphKind::Prefill || graph.token_capacity != 256);
    s.measured_graph_durations(&graphs).unwrap();
    let handle = add(&mut s, 1, 200, 1);
    s.request_mut(handle).unwrap().phase = RequestPhase::Prefill;
    let (values, age_price, scale) = s.lane_values(s.window_remaining().unwrap());
    let mut candidates = Vec::new();
    s.candidates(&mut candidates, &values, age_price);
    let mut candidate = *candidates.iter()
        .find(|c| c.kind == GraphKind::Prefill && c.capacity == 128)
        .unwrap();
    // The retained estimate stopped at a cut that the quoted selection omits.
    candidate.work = 100;
    assert_eq!(s.costs.duration(GraphKind::Prefill, 1, 256), None);
    let plan = s.available_plan(candidate, &values, age_price, scale, PlanOrigin::Ordinary)
        .unwrap();
    assert_eq!((plan.token_capacity, plan.lanes[0].tokens), (128, 128));
    assert_eq!(plan.estimated_duration_ns(), candidate.duration_ns);
    assert_eq!(plan.selected_cost.retained_ns, candidate.duration_ns);
    assert_eq!(plan.selection_value_rate(), candidate.rate.score);
    assert_eq!(plan.origin, PlanOrigin::Ordinary);
}

fn engine(active: usize, speculative: bool) -> RequestScheduler {
    engine_with_geometry(active, speculative, 64, None)
}

fn engine_with_geometry(
    active: usize, speculative: bool, page_tokens: usize, state_rows_per_request: Option<usize>,
) -> RequestScheduler {
    let mut s = RequestScheduler::new(
        [7; 32],
        SchedulerLimits {
            max_active: active,
            request_slots: active.next_power_of_two(),
            max_sequence_tokens: 8192,
            prefill_chunk_size: 512,
            pages: 1024,
            snapshots: 256,
        },
        SchedulerCapabilities {
            completion_token_capacity: 16,
            vocabulary: 1024,
            page_tokens,
            vision: crate::model::VisionCapabilities::disabled(),
            extra_features_per_image: 0,
            draft_pages_per_request: 0,
            completion_inputs: vec![],
            async_grammar_graphs: vec![],
            speculative_allocations: vec![],
            state_rows_per_request,
            core_parameters: vec![],
        },
    )
    .unwrap();
    let mut graphs = super::tests::duration_graphs(active);
    for g in &mut graphs {
        g.estimated_duration_ns = match g.kind {
            GraphKind::Prefill => (g.token_capacity as u64 / 64 + 1) * MS,
            GraphKind::Decode => MS + (g.batch_capacity as u64 - 1) * MS / 4,
            GraphKind::Speculative => {
                MS + (g.batch_capacity as u64 - 1) * MS / 4 + (g.token_capacity as u64 - 1) * MS / 2
            }
            _ => MS / 10,
        };
    }
    s.measured_graph_durations(&graphs).unwrap();
    if speculative {
        s.enable_speculation(&[1, 2, 4, 8]).unwrap();
    }
    s
}

fn add(s: &mut RequestScheduler, id: u32, prompt: usize, output: u32) -> RequestHandle {
    s.admit(RequestSpec {
        prompt: vec![id; prompt],
        message_boundaries: vec![],
        conditioning: vec![],
        max_new_tokens: output,
        grammar_constrained: false,
        prompt_logprobs: false,
        prefill_only: false,
        growable_output: false,
        preserve_message_anchor: false,
        cache_write_policy: Default::default(),
    })
    .unwrap()
}

fn complete(
    s: &mut RequestScheduler,
    plan: &ScheduledPlan,
    fence: Fence,
    accepted: usize,
    publish: bool,
) {
    complete_timed(s, plan, fence, accepted, publish, Default::default());
}

fn completion_records(
    s: &RequestScheduler,
    plan: &ScheduledPlan,
    fence: Fence,
    accepted: usize,
) -> Vec<CompletionRecord> {
    let mut records = vec![CompletionRecord::default(); s.limits.request_capacity()];
    for (row, lane) in plan.lanes.iter().enumerate() {
        let kind = plan.lane_kind(row);
        let Ok(r) = s.request(lane.request) else {
            continue;
        };
        let count = match kind {
            GraphKind::Prefill | GraphKind::TerminalPrefill => {
                usize::from(r.consumed_tokens + lane.tokens as u64 == r.prompt_tokens as u64)
            }
            GraphKind::Resume | GraphKind::Decode => 1,
            GraphKind::Speculative => lane.tokens.min(accepted + 1),
            _ => 0,
        };
        let consumed = if kind == GraphKind::Speculative {
            r.consumed_tokens + count as u64
        } else {
            lane.start_position + lane.tokens as u64
        };
        let generated = r.generated_tokens + count as u32;
        let mut record = CompletionRecord {
            generation: lane.request.generation as i64,
            submission_sequence: fence.0 as i64,
            consumed_tokens: consumed as i64,
            generated_tokens: generated as i64,
            token_id: if count == 0 { -1 } else { 99 },
            status: if count > 0 && generated == r.max_new_tokens {
                2
            } else {
                1
            },
            ..Default::default()
        };
        if kind == GraphKind::Speculative {
            let mut tokens = vec![-1; 16];
            tokens[..count].fill(99);
            record.vector = Some(TokenVector {
                emitted_count: count as i64,
                offered_drafts: (plan.token_capacity - 1) as i64,
                accepted_drafts: (count - 1) as i64,
                verification_width: plan.token_capacity as i64,
                draft_cache_consumed: -1,
                tokens,
                ..Default::default()
            });
        }
        records[lane.request.slot as usize] = record;
    }
    records
}

fn complete_timed(
    s: &mut RequestScheduler,
    plan: &ScheduledPlan,
    fence: Fence,
    accepted: usize,
    publish: bool,
    timing: ExecutionTiming,
) {
    let records = completion_records(s, plan, fence, accepted);
    let output = s.complete(fence, &records, timing).unwrap();
    if publish {
        for token in output {
            s.published_output(token.request, fence).unwrap();
        }
    }
    finish_idle(s);
}

/// Retires every request that is finishing with no pending work.
fn finish_idle(s: &mut RequestScheduler) {
    let finished: Vec<_> = s
        .slots
        .iter()
        .filter_map(|slot| slot.request.as_ref())
        .filter(|r| r.phase == RequestPhase::Finishing && r.pending == 0)
        .map(|r| r.handle)
        .collect();
    for h in finished {
        s.finish(h).unwrap();
    }
}

fn step(s: &mut RequestScheduler, accepted: usize) -> ScheduledPlan {
    let plan = s.plan().expect("runnable trace must make progress");
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&plan, fence).unwrap();
    s.advance_to(s.now_ns + plan.estimated_duration_ns())
        .unwrap();
    complete_timed(
        s,
        &plan,
        fence,
        accepted,
        true,
        gpu_time(plan.estimated_duration_ns()),
    );
    plan
}

fn ready(s: &mut RequestScheduler, handles: &[RequestHandle]) {
    for _ in 0..200 {
        if handles
            .iter()
            .all(|h| s.request(*h).unwrap().phase == RequestPhase::Decode)
        {
            return;
        }
        step(s, 0);
    }
    panic!("requests did not reach decode");
}

#[test]
fn a_speculative_burst_counts_one_published_delivery() {
    let mut s = engine(1, true);
    s.fixed_speculative_width(Some(8)).unwrap();
    let h = add(&mut s, 1, 65, 64);
    ready(&mut s, &[h]);
    let deliveries = s.request(h).unwrap().accounting.published_deliveries;
    let output = s.request(h).unwrap().generated_tokens;
    step(&mut s, 7);
    let request = s.request(h).unwrap();
    assert_eq!(request.generated_tokens, output + 8);
    assert_eq!(request.accounting.published_deliveries, deliveries + 1);
    assert_eq!(request.accounting.last_output_fence, Some(s.completed));
}

#[test]
fn publication_requires_a_matching_output_completion() {
    let mut s = engine(1, true);
    let h = add(&mut s, 1, 65, 64);
    assert!(s.published_output(h, Fence(0)).is_err());
    step(&mut s, 0);
    assert!(s.published_output(h, s.completed).is_err());
    ready(&mut s, &[h]);
    let earlier = s.request(h).unwrap().accounting.last_output_fence.unwrap();
    step(&mut s, 1);
    let before = *s.request(h).unwrap().accounting();
    assert!(s.published_output(h, earlier).is_err());
    assert!(s.published_output(h, Fence(s.submitted.0 + 1)).is_err());
    assert_eq!(
        s.request(h).unwrap().accounting.last_output_ns,
        before.last_output_ns
    );
    assert_eq!(
        s.request(h).unwrap().accounting.published_deliveries,
        before.published_deliveries
    );
}

#[test]
fn large_cohort_search_covers_high_slots_without_growing_scratch() {
    let mut s = engine(64, true);
    let handles: Vec<_> = (1..=64).map(|id| add(&mut s, id, 1, 64)).collect();
    for h in &handles {
        let r = s.request_mut(*h).unwrap();
        r.phase = RequestPhase::Decode;
        r.consumed_tokens = 1;
        r.scheduled_consumed = 1;
        r.generated_tokens = 1;
    }
    s.advance_to(100 * MS).unwrap();
    for h in &handles[..63] {
        s.request_mut(*h).unwrap().accounting.last_output_ns = Some(s.now_ns);
    }
    let capacity = s.candidates.borrow().capacity();
    let plan = s.plan().unwrap();
    assert!(plan.lanes.iter().any(|l| l.request == handles[63]));
    assert!(plan.selection_value_rate().is_finite());
    assert_eq!(s.candidates.borrow().capacity(), capacity);
    assert!(plan.lanes.iter().all(|l| l.tokens <= plan.token_capacity));
}

#[test]
fn prefix_restore_earns_no_credit_for_reused_prompt_tokens() {
    let mut s = engine(1, false);
    let seed = add(&mut s, 1, 65, 1);
    while s.request(seed).is_ok() {
        step(&mut s, 0);
    }
    let h = add(&mut s, 1, 65, 32);
    assert_eq!(s.request(h).unwrap().reused_prompt_tokens(), 65);
    assert_eq!(s.request(h).unwrap().accounting.committed_prefill_tokens, 0);
    let restore = step(&mut s, 0);
    assert_eq!(restore.kind, GraphKind::Restore);
    assert_eq!(s.request(h).unwrap().accounting.committed_output_tokens, 0);
    let resume = step(&mut s, 0);
    assert_eq!(resume.kind, GraphKind::Resume);
    let r = s.request(h).unwrap();
    assert_eq!(r.accounting.committed_output_tokens, 1);
}

#[test]
fn host_delays_do_not_change_speculative_graph_selection() {
    for queued in [false, true] {
        for stale in [false, true] {
            let mut s = engine(1, true);
            s.configure_policy(PolicyConfig::throughput()).unwrap();
            let handle = add(&mut s, 1, 64, 4096);
            ready(&mut s, &[handle]);
            if stale {
                s.advance_to(s.now_ns + s.policy.estimate_ttl_ns).unwrap();
            }
            let plan = s.plan().unwrap();
            let key = cost::Key::from_step(&plan);
            let gpu_ns = plan.estimated_duration_ns();
            let mut timing = gpu_time(gpu_ns);
            timing.wall_ns = 100 * gpu_ns;
            timing.queued = queued;
            s.observe_execution(&plan, timing);
            assert_eq!(s.estimated_duration_ns(&plan), Some(gpu_ns));
            assert_eq!(cost::Key::from_step(&s.plan().unwrap()), key);
        }
    }
}

#[test]
fn a_plan_keeps_its_duration_when_the_graph_estimate_changes() {
    let mut s = engine(1, false);
    add(&mut s, 1, 1, 32);
    let plan = s.plan().unwrap();
    let estimate = plan.estimated_duration_ns();
    let selected = plan.selected_cost;
    s.advance_to(1).unwrap();
    s.observe_execution(
        &plan,
        ExecutionTiming {
            gpu_ns: [
                Some(80 * MS),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            ],
            ..Default::default()
        },
    );
    assert_ne!(s.estimated_duration_ns(&plan), Some(estimate));
    assert_eq!(plan.estimated_duration_ns(), estimate);
    s.commit(&plan, Fence(1)).unwrap();
    let timing = s.submitted_timing(Fence(1)).unwrap();
    assert_eq!(timing.retained_ns, selected.retained_ns);
    assert_eq!(timing.observed_at_ns, selected.observed_at_ns);
    assert_eq!(timing.freshness, selected.freshness);
    assert_eq!(timing.selected_at_ns, 0);
    assert_eq!(timing.commit_ns, 1);
    assert_ne!(timing.retained_ns, s.estimated_duration_ns(&plan).unwrap());
    assert_eq!(s.window_remaining(), Some(estimate));
}

#[test]
fn atomic_prefill_respects_spans_without_a_duration_cap() {
    let mut s = engine(1, false);
    let h = add(&mut s, 1, 256, 32);
    s.set_prefill_spans(h, &[0..256]).unwrap();
    step(&mut s, 0);
    let plan = s.plan().unwrap();
    assert_eq!(
        (plan.kind, plan.token_capacity, plan.lanes[0].tokens),
        (GraphKind::Prefill, 256, 256)
    );
    step(&mut s, 0);
    assert_eq!(s.request(h).unwrap().consumed_tokens, 256);
}

#[test]
fn short_prefill_does_not_explore_padding_after_the_smallest_shape_is_measured() {
    let mut s = cold_engine(1, false);
    s.prefill_graphs(&[64, 128, 512]).unwrap();
    let h = add(&mut s, 1, 130, 32);
    s.request_mut(h).unwrap().message_boundaries = vec![17];
    assert_eq!(measured_step(&mut s, MS / 10, 0).kind, GraphKind::Init);
    let first = measured_step(&mut s, MS, 0);
    assert_eq!((first.token_capacity, first.lanes[0].tokens), (64, 17));
    assert_eq!(measured_step(&mut s, MS / 10, 0).kind, GraphKind::Snapshot);
    let second = measured_step(&mut s, 2 * MS, 0);
    assert_eq!((second.token_capacity, second.lanes[0].tokens), (128, 113));
    s.cancel(h).unwrap();
    let h = add(&mut s, 2, 48, 32);
    assert_eq!(measured_step(&mut s, MS / 10, 0).kind, GraphKind::Init);
    let tail = s.plan().unwrap();
    assert_eq!((tail.token_capacity, tail.lanes[0].tokens), (64, 48));
    s.cancel(h).unwrap();
}

#[test]
fn indeterminate_and_equal_costs_naturally_choose_full_useful_prefill() {
    for known in [false, true] {
        let mut s = cold_engine(1, false);
        if known {
            let mut graphs = super::tests::duration_graphs(1);
            for graph in &mut graphs {
                graph.estimated_duration_ns = MS;
            }
            s.measured_graph_durations(&graphs).unwrap();
        }
        let h = add(&mut s, 1, 4096, 64);
        measured_step(&mut s, MS / 10, 0);
        let plan = measured_step(&mut s, 5 * MS, 0);
        assert_eq!(plan.kind, GraphKind::Prefill);
        assert_eq!((plan.token_capacity, plan.lanes[0].tokens), (512, 512));
        let credit = s.request(h).unwrap().accounting();
        assert_eq!(credit.committed_prefill_tokens, 512);
        assert_eq!(credit.committed_output_tokens, 0);
    }
}

#[test]
fn indeterminate_and_equal_costs_naturally_choose_full_useful_speculation() {
    for known in [false, true] {
        for (limit, width) in [(64, 8), (3, 2)] {
            let mut s = cold_engine(1, true);
            if known {
                let mut graphs = super::tests::duration_graphs(1);
                for graph in &mut graphs {
                    graph.estimated_duration_ns = MS;
                }
                s.measured_graph_durations(&graphs).unwrap();
            }
            add(&mut s, 1, 1, limit);
            for kind in [GraphKind::Init, GraphKind::Prefill, GraphKind::Snapshot] {
                assert_eq!(measured_step(&mut s, MS / 10, 0).kind, kind);
            }
            let plan = s.plan().unwrap();
            assert_eq!(plan.kind, GraphKind::Speculative);
            assert_eq!((plan.token_capacity, plan.lanes[0].tokens), (width, width));
        }
    }
}

#[test]
fn indeterminate_execution_occupies_the_submission_window_until_completion() {
    let mut s = cold_engine(2, false);
    add(&mut s, 1, 1, 64);
    let plan = s.plan().unwrap();
    assert_eq!(plan.estimated_duration_ns(), 0);
    assert!(plan.requires_feedback);
    s.commit(&plan, Fence(1)).unwrap();
    add(&mut s, 2, 1, 64);
    assert!(!s.submission_window_available(0));
    assert!(!s.submission_window_available(MS));
    assert!(s.plan().is_none());
    s.advance_to(MS).unwrap();
    complete(&mut s, &plan, Fence(1), 0, true);
    s.observe_execution(
        &plan,
        ExecutionTiming {
            gpu_ns: [
                Some(MS),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            ],
            ..Default::default()
        },
    );
    assert_eq!(s.estimated_duration_ns(&plan), Some(MS));
    assert!(s.plan().is_some());
}

#[test]
fn stale_graph_cost_retains_its_last_valid_observation_and_resets_the_median() {
    let mut s = cold_engine(1, false);
    add(&mut s, 1, 1, 64);
    let plan = s.plan().unwrap();
    let ttl = s.policy.estimate_ttl_ns;
    s.advance_to(10 * MS).unwrap();
    s.observe_execution(
        &plan,
        ExecutionTiming {
            gpu_ns: [
                Some(MS),
                Some(2 * MS),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            ],
            ..Default::default()
        },
    );
    assert_eq!(s.estimated_duration_ns(&plan), Some(2 * MS));
    s.advance_to(10 * MS + ttl - 1).unwrap();
    assert_eq!(s.estimated_duration_ns(&plan), Some(2 * MS));
    s.observe_execution(
        &plan,
        ExecutionTiming {
            gpu_ns: [
                Some(0),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            ],
            ..Default::default()
        },
    );
    s.advance_to(10 * MS + ttl).unwrap();
    assert_eq!(s.estimated_duration_ns(&plan), Some(2 * MS));
    assert!(!s.costs.is_fresh(cost::Key::from_step(&plan)));
    s.observe_execution(
        &plan,
        ExecutionTiming {
            wall_ns: MS,
            ..Default::default()
        },
    );
    assert_eq!(s.estimated_duration_ns(&plan), Some(2 * MS));
    s.observe_execution(
        &plan,
        ExecutionTiming {
            gpu_ns: [
                Some(8 * MS),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            ],
            ..Default::default()
        },
    );
    assert_eq!(s.estimated_duration_ns(&plan), Some(8 * MS));
    s.observe_execution(
        &plan,
        ExecutionTiming {
            gpu_ns: [
                Some(16 * MS),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            ],
            ..Default::default()
        },
    );
    assert_eq!(s.estimated_duration_ns(&plan), Some(12 * MS));
}

#[test]
fn funded_stale_graph_recheck_recovers_a_poisoned_observation() {
    let mut s = engine(1, true);
    let h = add(&mut s, 1, 1, 64);
    ready(&mut s, &[h]);
    let mut graphs = super::tests::duration_graphs(1);
    for graph in &mut graphs {
        graph.estimated_duration_ns = if graph.token_capacity == 8 {
            2 * MS
        } else {
            4 * MS
        };
    }
    s.costs = super::tests::measured_costs(&graphs);
    let plan = s.plan().unwrap();
    assert_eq!(plan.token_capacity, 8);
    s.observe_execution(
        &plan,
        ExecutionTiming {
            gpu_ns: [
                Some(1_000 * MS),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            ],
            ..Default::default()
        },
    );
    assert_eq!(s.estimated_duration_ns(&plan), Some(501_000_000));
    assert_ne!(s.plan().unwrap().token_capacity, 8);
    let ttl = s.policy.estimate_ttl_ns;
    s.advance_to(ttl / 2).unwrap();
    for width in [1, 2, 4] {
        let mut other = (*plan).clone();
        other.token_capacity = width;
        other.draft_tokens = width - 1;
        other.packed_token_capacity = other.batch_capacity * width;
        s.observe_execution(
            &other,
            ExecutionTiming {
                gpu_ns: [
                    Some(4 * MS),
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                ],
                ..Default::default()
            },
        );
    }
    s.advance_to(ttl).unwrap();
    assert_ne!(s.plan().unwrap().token_capacity, 8);
    s.refresh.credit_ns = refresh::CREDIT_CAP_NS;
    let retry = measured_step(&mut s, 2 * MS, 7);
    assert_eq!(
        (retry.token_capacity, retry.estimated_duration_ns()),
        (8, 501_000_000)
    );
    assert!(matches!(retry.origin, PlanOrigin::RefreshStart(_)));
    assert_eq!(s.estimated_duration_ns(&retry), Some(2 * MS));
}

#[test]
fn neglected_stale_shapes_require_funding_while_the_winner_stays_fresh() {
    let mut s = cold_engine(1, true);
    s.configure_policy(PolicyConfig {
        estimate_ttl_ns: 20 * MS,
        ..s.policy.clone()
    })
    .unwrap();
    let h = add(&mut s, 1, 1, 1024);
    for _ in 0..3 {
        measured_step(&mut s, MS / 10, 0);
    }
    let mut widths = Vec::new();
    for _ in 0..4 {
        widths.push(measured_step(&mut s, MS, 7).token_capacity);
    }
    assert_eq!(widths, [8, 4, 2, 1]);
    for _ in 0..15 {
        assert_eq!(measured_step(&mut s, MS, 7).token_capacity, 8);
    }
    for _ in 0..10 {
        let plan = measured_step(&mut s, MS, 7);
        assert_eq!(plan.token_capacity, 8);
        assert_eq!(plan.origin, PlanOrigin::Ordinary);
    }
    let mut retried = Vec::new();
    for _ in 0..3 {
        s.refresh.credit_ns = refresh::CREDIT_CAP_NS;
        let plan = measured_step(&mut s, MS, 7);
        if matches!(plan.origin, PlanOrigin::RefreshStart(_)) {
            retried.push(plan.token_capacity);
        }
    }
    assert!(retried.contains(&4) && retried.contains(&2) && retried.contains(&1));
    assert!(!retried.contains(&8));
    assert!(s.request(h).unwrap().accounting.committed_output_tokens > 0);
}

fn gpu_time(ns: u64) -> ExecutionTiming {
    let mut gpu_ns = [None; 16];
    gpu_ns[0] = Some(ns);
    ExecutionTiming {
        gpu_ns,
        ..Default::default()
    }
}

fn price_close(actual: utility::ServicePrice, expected: utility::ServicePrice) {
    assert!((actual.log_price(1.0) - expected.log_price(1.0)).abs() < 1e-12);
}

#[test]
fn service_uses_validated_progress_and_serial_execution_time_once() {
    let mut s = engine(1, false);
    let h = add(&mut s, 1, 4096, 32);
    step(&mut s, 0);
    let plan = s.plan().unwrap();
    assert_eq!(plan.kind, GraphKind::Prefill);
    let rate = s.service_rates(s.request(h).unwrap()).0.unwrap();
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&plan, fence).unwrap();
    let mut expected = s.request(h).unwrap().accounting.service.tokens.unwrap();
    expected.observe(
        500.0,
        plan.lanes[0].tokens as f64,
        rate,
        s.policy.adaptation_ms,
    );
    let mut timing = gpu_time(2 * MS);
    timing.gpu_ns[1] = Some(3 * MS);
    timing.wall_ns = 500 * MS;
    s.advance_to(s.now_ns + timing.wall_ns).unwrap();
    complete_timed(&mut s, &plan, fence, 0, true, timing);
    price_close(
        s.request(h).unwrap().accounting.service.tokens.unwrap(),
        expected,
    );
    s.advance_to(s.now_ns + 100 * MS).unwrap();
    price_close(
        s.request(h).unwrap().accounting.service.tokens.unwrap(),
        expected,
    );
}

#[test]
fn pipelined_frames_use_ordered_completion_deltas_and_one_delivery_per_frame() {
    let mut s = engine(1, false);
    let h = add(&mut s, 1, 65, 32);
    ready(&mut s, &[h]);
    let (token_rate, _) = s.service_rates(s.request(h).unwrap());
    let first = s.plan().unwrap();
    let a = Fence(s.submitted.0 + 1);
    s.commit(&first, a).unwrap();
    let second = s.plan().unwrap();
    let b = Fence(a.0 + 1);
    s.commit(&second, b).unwrap();
    let before = s.request(h).unwrap().accounting;
    let mut tokens = before.service.tokens.unwrap();
    let mut deliveries = before.service.deliveries.unwrap();
    for (plan, fence, ms) in [(&first, a, 2), (&second, b, 3)] {
        tokens.observe(ms as f64, 1.0, token_rate.unwrap(), s.policy.adaptation_ms);
        deliveries.observe(ms as f64, ms as f64, 1.0, s.policy.adaptation_ms);
        complete_timed(&mut s, plan, fence, 0, true, gpu_time(ms * MS));
        let after = s.request(h).unwrap().accounting;
        price_close(after.service.tokens.unwrap(), tokens);
        price_close(after.service.deliveries.unwrap(), deliveries);
    }
    assert_eq!(
        s.request(h).unwrap().accounting.published_deliveries,
        before.published_deliveries + 2
    );
}

#[test]
fn speculative_token_volume_and_visible_burst_service_have_separate_prices() {
    let mut s = engine(1, true);
    s.fixed_speculative_width(Some(8)).unwrap();
    let h = add(&mut s, 1, 65, 64);
    ready(&mut s, &[h]);
    let (token_rate, _) = s.service_rates(s.request(h).unwrap());
    let plan = s.plan().unwrap();
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&plan, fence).unwrap();
    let before = s.request(h).unwrap().accounting.service;
    let mut token_price = before.tokens.unwrap();
    token_price.observe(30.0, 8.0, token_rate.unwrap(), s.policy.adaptation_ms);
    let mut hidden_price = before.deliveries.unwrap();
    hidden_price.observe(30.0, 0.0, 1.0, s.policy.adaptation_ms);
    complete_timed(&mut s, &plan, fence, 7, false, gpu_time(30 * MS));
    price_close(
        s.request(h).unwrap().accounting.service.tokens.unwrap(),
        token_price,
    );
    price_close(
        s.request(h).unwrap().accounting.service.deliveries.unwrap(),
        hidden_price,
    );
    let mut published_price = before.deliveries.unwrap();
    published_price.observe(30.0, 30.0, 1.0, s.policy.adaptation_ms);
    for _ in 0..8 {
        s.published_output(h, fence).unwrap();
        price_close(
            s.request(h).unwrap().accounting.service.deliveries.unwrap(),
            published_price,
        );
    }
}

#[test]
fn invalid_completion_changes_neither_prices_nor_cost_estimates() {
    let mut s = engine(1, false);
    let h = add(&mut s, 1, 65, 32);
    ready(&mut s, &[h]);
    let plan = s.plan().unwrap();
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&plan, fence).unwrap();
    let before = s.request(h).unwrap().accounting.service;
    let cost = s.estimated_duration_ns(&plan);
    let mut records = completion_records(&s, &plan, fence, 0);
    records[h.slot as usize].generation += 1;
    assert!(s.complete(fence, &records, gpu_time(100 * MS)).is_err());
    price_close(
        s.request(h).unwrap().accounting.service.tokens.unwrap(),
        before.tokens.unwrap(),
    );
    price_close(
        s.request(h).unwrap().accounting.service.deliveries.unwrap(),
        before.deliveries.unwrap(),
    );
    assert_eq!(s.estimated_duration_ns(&plan), cost);
    assert_eq!(s.submitted_step(fence).unwrap(), &plan.step);
}

#[test]
fn missing_device_timing_does_not_substitute_host_or_estimated_time() {
    for gpu_ns in [None, Some(0)] {
        let mut s = engine(1, false);
        let h = add(&mut s, 1, 65, 32);
        ready(&mut s, &[h]);
        let plan = s.plan().unwrap();
        let fence = Fence(s.submitted.0 + 1);
        s.commit(&plan, fence).unwrap();
        let before = s.request(h).unwrap().accounting.service;
        let mut timing = gpu_time(0);
        timing.gpu_ns[0] = gpu_ns;
        timing.wall_ns = 500 * MS;
        complete_timed(&mut s, &plan, fence, 0, true, timing);
        price_close(
            s.request(h).unwrap().accounting.service.tokens.unwrap(),
            before.tokens.unwrap(),
        );
        price_close(
            s.request(h).unwrap().accounting.service.deliveries.unwrap(),
            before.deliveries.unwrap(),
        );
    }
}

#[test]
fn an_arrival_during_a_graph_is_not_charged_for_unavailable_service() {
    let mut s = engine(2, false);
    let first = add(&mut s, 1, 65, 32);
    ready(&mut s, &[first]);
    let plan = s.plan().unwrap();
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&plan, fence).unwrap();
    let arrival = add(&mut s, 2, 65, 32);
    complete_timed(&mut s, &plan, fence, 0, true, gpu_time(10 * MS));
    assert!(
        s.request(arrival)
            .unwrap()
            .accounting
            .service
            .tokens
            .is_none()
    );
}

#[test]
fn service_snapshot_does_not_update_a_reused_request_slot() {
    let mut s = engine(2, false);
    let first = add(&mut s, 1, 65, 32);
    ready(&mut s, &[first]);
    let plan = s.plan().unwrap();
    let cancelled = add(&mut s, 2, 65, 32);
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&plan, fence).unwrap();
    assert!(
        s.request(cancelled)
            .unwrap()
            .accounting
            .service
            .tokens
            .is_some()
    );
    s.cancel(cancelled).unwrap();
    let replacement = add(&mut s, 3, 65, 32);
    assert_eq!(replacement.slot, cancelled.slot);
    assert_ne!(replacement.generation, cancelled.generation);
    complete_timed(&mut s, &plan, fence, 0, true, gpu_time(10 * MS));
    assert!(
        s.request(replacement)
            .unwrap()
            .accounting
            .service
            .tokens
            .is_none()
    );
}

#[test]
fn stale_costs_remain_available_as_service_normalizers() {
    let mut s = engine(1, true);
    let h = add(&mut s, 1, 65, 32);
    ready(&mut s, &[h]);
    assert!(s.service_rates(s.request(h).unwrap()).0.is_some());
    let rates = s.service_rates(s.request(h).unwrap());
    s.advance_to(s.now_ns + s.policy.estimate_ttl_ns).unwrap();
    assert_eq!(s.service_rates(s.request(h).unwrap()), rates);
}

#[test]
fn unserved_prices_grow_with_device_time_and_inbound_waiters_are_excluded() {
    let mut s = engine(3, false);
    let first = add(&mut s, 1, 65, 64);
    ready(&mut s, &[first]);
    let plan = s.plan().unwrap();
    let waiting = add(&mut s, 2, 4096, 64);
    let inbound = add(&mut s, 3, 4096, 64);
    s.request_mut(inbound).unwrap().phase = RequestPhase::Inbound;
    let rate = s.service_rates(s.request(waiting).unwrap()).0.unwrap();
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&plan, fence).unwrap();
    let mut expected = s
        .request(waiting)
        .unwrap()
        .accounting
        .service
        .tokens
        .unwrap();
    expected.observe(50.0, 0.0, rate, s.policy.adaptation_ms);
    complete_timed(&mut s, &plan, fence, 0, true, gpu_time(50 * MS));
    price_close(
        s.request(waiting)
            .unwrap()
            .accounting
            .service
            .tokens
            .unwrap(),
        expected,
    );
    assert!(
        s.request(inbound)
            .unwrap()
            .accounting
            .service
            .tokens
            .is_none()
    );
    assert!(
        s.request(inbound)
            .unwrap()
            .accounting
            .service
            .deliveries
            .is_none()
    );
}

#[test]
fn price_updates_preserve_an_unrelated_immutable_plan() {
    let mut s = engine(2, false);
    let first = add(&mut s, 1, 65, 64);
    ready(&mut s, &[first]);
    let plan = s.plan().unwrap();
    let second = add(&mut s, 2, 4096, 64);
    s.request_mut(second).unwrap().phase = RequestPhase::Prefill;
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&plan, fence).unwrap();
    let other = s.phase_plan(GraphKind::Prefill, Some(second));
    assert_eq!(other.lanes.len(), 1);
    assert_eq!(other.lanes[0].request, second);
    complete_timed(&mut s, &plan, fence, 0, true, gpu_time(MS));
    s.commit(&other, Fence(fence.0 + 1)).unwrap();
}

#[test]
fn late_publication_cannot_rewind_prices_past_another_completion() {
    let mut s = engine(1, false);
    let h = add(&mut s, 1, 65, 64);
    ready(&mut s, &[h]);
    let first = s.plan().unwrap();
    let a = Fence(s.submitted.0 + 1);
    s.commit(&first, a).unwrap();
    complete_timed(&mut s, &first, a, 0, false, gpu_time(MS));
    let second = s.plan().unwrap();
    let b = Fence(a.0 + 1);
    s.commit(&second, b).unwrap();
    complete_timed(&mut s, &second, b, 0, false, gpu_time(MS));
    let before = s.request(h).unwrap().accounting.service.deliveries.unwrap();
    assert!(s.published_output(h, a).is_err());
    price_close(
        s.request(h).unwrap().accounting.service.deliveries.unwrap(),
        before,
    );
    s.published_output(h, b).unwrap();
}

#[test]
fn first_published_output_initializes_delivery_history_and_preserves_token_price() {
    let mut s = engine(1, false);
    let h = add(&mut s, 1, 65, 64);
    step(&mut s, 0);
    let prefill = s.plan().unwrap();
    let a = Fence(s.submitted.0 + 1);
    s.commit(&prefill, a).unwrap();
    let mut tokens = s.request(h).unwrap().accounting.service.tokens.unwrap();
    let rate = s.service_rates(s.request(h).unwrap()).0.unwrap();
    tokens.observe(3.0, 66.0, rate, s.policy.adaptation_ms);
    complete_timed(&mut s, &prefill, a, 0, true, gpu_time(3 * MS));
    let service = s.request(h).unwrap().accounting.service;
    price_close(service.tokens.unwrap(), tokens);
    let deliveries = utility::ServicePrice::initial(1.0);
    price_close(service.deliveries.unwrap(), deliveries);
    let snapshot = s.plan().unwrap();
    assert_eq!(snapshot.kind, GraphKind::Snapshot);
    s.commit(&snapshot, Fence(a.0 + 1)).unwrap();
    let service = s.request(h).unwrap().accounting.service;
    price_close(service.tokens.unwrap(), tokens);
    price_close(service.deliveries.unwrap(), deliveries);
}

fn cold_engine(active: usize, speculative: bool) -> RequestScheduler {
    let mut s = engine(active, speculative);
    s.graph_durations(&super::tests::duration_graphs(active))
        .unwrap();
    s
}

fn measured_step(s: &mut RequestScheduler, duration_ns: u64, accepted: usize) -> ScheduledPlan {
    let plan = s.plan().expect("runnable request must make progress");
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&plan, fence).unwrap();
    s.advance_to(s.now_ns + duration_ns).unwrap();
    complete_timed(s, &plan, fence, accepted, true, gpu_time(duration_ns));
    plan
}

fn interactive_engine(active: usize, speculative: bool) -> RequestScheduler {
    let mut s = RequestScheduler::new(
        [17; 32],
        SchedulerLimits {
            max_active: active,
            request_slots: active.next_power_of_two(),
            max_sequence_tokens: 65536,
            prefill_chunk_size: 4096,
            pages: 32768,
            snapshots: 256,
        },
        SchedulerCapabilities {
            completion_token_capacity: 16,
            vocabulary: 1024,
            page_tokens: 64,
            vision: crate::model::VisionCapabilities::disabled(),
            extra_features_per_image: 0,
            draft_pages_per_request: 0,
            completion_inputs: vec![],
            async_grammar_graphs: vec![],
            speculative_allocations: vec![],
            state_rows_per_request: None,
            core_parameters: vec![],
        },
    )
    .unwrap();
    s.prefill_graphs(&[64, 128, 256, 512, 1024, 2048, 4096])
        .unwrap();
    if speculative {
        s.enable_speculation(&[1, 3, 8]).unwrap();
    }
    let mut graphs = super::tests::duration_graphs(active);
    for g in &mut graphs {
        g.estimated_duration_ns = match g.kind {
            GraphKind::Prefill => 2 * MS + g.token_capacity as u64 * MS / 64,
            GraphKind::Decode => (15 + 2 * (g.batch_capacity as u64 - 1)) * MS,
            GraphKind::Speculative => {
                let solo = match g.token_capacity {
                    1 => 15 * MS,
                    3 => 17_300_000,
                    8 => 30 * MS,
                    n => (15 + 2 * n as u64) * MS,
                };
                solo + 2 * (g.batch_capacity as u64 - 1) * MS
            }
            _ => MS / 10,
        };
    }
    s.measured_graph_durations(&graphs).unwrap();
    s
}

fn set_cost(s: &mut RequestScheduler, kind: GraphKind, batch: usize, capacity: usize, nanos: u64) {
    let step = ScheduledStep {
        draft_tokens: if kind == GraphKind::Speculative { capacity - 1 } else { 0 },
        packed_token_capacity: if kind == GraphKind::Speculative { batch * capacity } else { 0 },
        kind,
        batch_capacity: batch,
        token_capacity: capacity,
        mixed: None,
        lanes: Vec::new(),
        requires_feedback: false,
    };
    s.costs.set_measured(&step, nanos);
}

#[test]
fn long_conversations_use_work_budget_and_cross_unselected_messages() {
    let mut s = interactive_engine(32, false);
    let mut handles = Vec::new();
    for id in 1..=4 {
        handles.push(s.admit(RequestSpec {
            prompt: vec![id; 32768],
            message_boundaries: (32..32768).step_by(32).collect(),
            conditioning: vec![],
            max_new_tokens: 2,
            grammar_constrained: false,
            prompt_logprobs: false,
            prefill_only: false,
            growable_output: false,
            preserve_message_anchor: false,
            cache_write_policy: Default::default(),
        }).unwrap());
    }
    let mut full_chunks = 0;
    let mut prefill_calls = 0;
    for _ in 0..10000 {
        if handles.iter().all(|&h| s.request(h).is_err()) {
            break;
        }
        let plan = step(&mut s, 0);
        if plan.kind == GraphKind::Prefill {
            prefill_calls += 1;
            full_chunks += usize::from(plan.lanes[0].tokens == 4096);
        }
    }
    assert!(handles.iter().all(|&h| s.request(h).is_err()));
    assert!(s.stats().message_checkpoints >= 4);
    assert!(s.stats().checkpoint_extra_work_ns <= 4 * (8 * 66 + 15) * MS / 20);
    assert!(full_chunks >= 4 * 6);
    assert!(prefill_calls <= 4 * 24, "{prefill_calls} prefill calls, {full_chunks} full chunks");
    assert_eq!(s.stats().snapshot_evictions, 0);
}

#[test]
fn one_two_and_sixteen_long_prefills_use_full_efficient_chunks() {
    for count in [1, 2, 16] {
        let mut s = interactive_engine(count, true);
        let handles: Vec<_> = (1..=count as u32)
            .map(|id| add(&mut s, id, 32768, 128))
            .collect();
        let mut chunks = 0;
        while chunks < count * 3 {
            let plan = step(&mut s, 0);
            if plan.kind == GraphKind::Prefill {
                assert_eq!((plan.token_capacity, plan.lanes[0].tokens), (4096, 4096));
                chunks += 1;
            }
            assert!(
                handles
                    .iter()
                    .all(|h| s.request(*h).unwrap().generated_tokens == 0)
            );
        }
        assert!(
            handles
                .iter()
                .all(|h| s.request(*h).unwrap().consumed_tokens > 0)
        );
    }
}

#[test]
fn small_prefill_tails_choose_the_best_effective_value_rate() {
    for (prompt, capacity) in [(64, 64), (511, 512), (4095, 4096)] {
        let mut s = interactive_engine(1, false);
        add(&mut s, 1, prompt, 128);
        assert_eq!(step(&mut s, 0).kind, GraphKind::Init);
        let plan = s.plan().unwrap();
        assert_eq!(plan.kind, GraphKind::Prefill);
        assert_eq!(
            (plan.token_capacity, plan.lanes[0].tokens),
            (capacity, prompt)
        );
    }
}

#[test]
fn equivalent_prefill_tails_use_the_smaller_graph_despite_a_faster_padded_estimate() {
    let mut s = interactive_engine(1, false);
    set_cost(&mut s, GraphKind::Prefill, 1, 4096, MS);
    add(&mut s, 1, 64, 128);
    step(&mut s, 0);
    let plan = s.plan().unwrap();
    assert_eq!((plan.token_capacity, plan.lanes[0].tokens), (64, 64));
}

#[test]
fn efficient_thirty_millisecond_speculation_beats_seventeen_millisecond_rounds() {
    let mut s = interactive_engine(1, true);
    let h = add(&mut s, 1, 64, 2048);
    ready(&mut s, &[h]);
    for _ in 0..128 {
        s.request_mut(h).unwrap().acceptance.observe(0, 7, 7, true, None);
    }
    let plan = s.plan().unwrap();
    assert_eq!(
        (plan.kind, plan.token_capacity, plan.estimated_duration_ns()),
        (GraphKind::Speculative, 8, 30 * MS)
    );
    for _ in 0..256 {
        s.request_mut(h).unwrap().acceptance.observe(0, 7, 0, true, None);
    }
    assert!(s.plan().unwrap().token_capacity < 8);
}

#[test]
fn equivalent_decode_work_uses_the_smaller_batch_despite_a_faster_padded_estimate() {
    let mut s = interactive_engine(4, false);
    let h = add(&mut s, 1, 64, 1024);
    ready(&mut s, &[h]);
    set_cost(&mut s, GraphKind::Decode, 4, 1, 10 * MS);
    let plan = s.plan().unwrap();
    assert_eq!((plan.batch_capacity, plan.lanes.len()), (1, 1));
    assert_eq!(plan.lanes[0].request, h);
}

#[test]
fn speculative_cohorts_are_selected_by_expected_lane_value() {
    let mut s = interactive_engine(8, true);
    let handles: Vec<_> = (1..=8).map(|id| add(&mut s, id, 64, 2048)).collect();
    for (index, h) in handles.iter().enumerate() {
        let r = s.request_mut(*h).unwrap();
        r.phase = RequestPhase::Decode;
        r.consumed_tokens = 64;
        r.scheduled_consumed = 64;
        r.generated_tokens = 1;
        for _ in 0..128 {
            r.acceptance
                .observe(0, 7, if index >= 6 { 7 } else { 0 }, true, None);
        }
    }
    for batch in [1, 2, 4, 6, 8] {
        for width in [1, 3, 8] {
            set_cost(&mut s, GraphKind::Speculative, batch, width, 200 * MS);
        }
    }
    set_cost(&mut s, GraphKind::Speculative, 2, 8, 30 * MS);
    let plan = s.plan().unwrap();
    assert_eq!((plan.batch_capacity, plan.token_capacity), (2, 8));
    assert_eq!(
        plan.lanes.iter().map(|l| l.request).collect::<Vec<_>>(),
        handles[6..]
    );
}

#[test]
fn two_long_decodes_keep_both_streams_flowing() {
    for accepted in [0, 7] {
        let mut s = interactive_engine(2, true);
        let handles = [add(&mut s, 1, 64, 2048), add(&mut s, 2, 64, 2048)];
        let mut last = [None; 2];
        let mut gaps = [0; 2];
        for _ in 0..200 {
            let plan = step(&mut s, accepted);
            if plan.kind == GraphKind::Speculative {
                for lane in &plan.lanes {
                    let i = handles.iter().position(|h| *h == lane.request).unwrap();
                    if let Some(t) = last[i] {
                        gaps[i] = gaps[i].max(s.now_ns - t);
                    }
                    last[i] = Some(s.now_ns);
                }
            }
        }
        assert!(
            handles
                .iter()
                .all(|h| s.request(*h).unwrap().generated_tokens > 100)
        );
        assert!(gaps.iter().all(|g| *g <= 2 * 32 * MS), "gaps={gaps:?}");
    }
}

#[test]
fn long_prefill_and_low_acceptance_decode_both_make_progress() {
    let mut s = interactive_engine(2, true);
    let decode = add(&mut s, 1, 64, 4096);
    ready(&mut s, &[decode]);
    for _ in 0..128 {
        s.request_mut(decode)
            .unwrap()
            .acceptance
            .observe(0, 7, 0, true, None);
    }
    let prefill = add(&mut s, 2, 32768, 128);
    let mut last = s.now_ns;
    let mut gap = 0;
    let mut prefill_chunks = 0;
    for _ in 0..400 {
        let plan = step(&mut s, 0);
        if plan.lanes.iter().any(|l| l.request == decode) && plan.kind == GraphKind::Speculative {
            gap = gap.max(s.now_ns - last);
            last = s.now_ns;
        }
        if plan.kind == GraphKind::Prefill {
            prefill_chunks += 1;
        }
        if s.request(prefill).is_ok_and(|r| r.consumed_tokens >= 32768) {
            break;
        }
    }
    assert!(s.request(prefill).unwrap().consumed_tokens >= 32768);
    assert!(s.request(decode).unwrap().generated_tokens > 1);
    gap = gap.max(s.now_ns - last);
    assert!(prefill_chunks >= 8);
    assert!(gap < 300 * MS, "output gap={} ms", gap / MS);
}

#[test]
fn nonterminal_prefill_frames_pipeline_two_deep_and_terminal_chunks_drain() {
    let mut s = interactive_engine(2, false);
    let h1 = add(&mut s, 1, 32768, 128);
    let h2 = add(&mut s, 2, 32768, 128);
    step(&mut s, 0);
    let first = s.plan().unwrap();
    assert_eq!((first.kind, first.token_capacity), (GraphKind::Prefill, 4096));
    assert!(!s.plan_requires_feedback(&first));
    let fence1 = Fence(s.submitted.0 + 1);
    s.commit(&first, fence1).unwrap();
    assert!(first.estimated_duration_ns() > 10 * MS);

    // Second nonterminal prefill pipelines into the second execution frame without draining.
    let second = s.plan().unwrap();
    assert_eq!((second.kind, second.token_capacity), (GraphKind::Prefill, 4096));
    assert!(!s.plan_requires_feedback(&second));
    if second.lanes[0].request == first.lanes[0].request {
        assert_eq!(second.lanes[0].start_position, 4096);
    }
    let fence2 = Fence(fence1.0 + 1);
    s.commit(&second, fence2).unwrap();
    // Window of 2 frames is now full.
    assert!(s.plan().is_none());

    // Completing frame 1 frees a slot immediately while frame 2 remains in flight.
    complete(&mut s, &first, fence1, 0, false);
    let third = s.plan().unwrap();
    assert_eq!((third.kind, third.token_capacity), (GraphKind::Prefill, 4096));
    complete(&mut s, &second, fence2, 0, false);
    assert!(s.request(h1).is_ok() && s.request(h2).is_ok());

    // A terminal prefill chunk reaching prompt_tokens still drains as a feedback barrier.
    let mut term = interactive_engine(2, false);
    let short = add(&mut term, 1, 4096, 128);
    add(&mut term, 2, 32768, 128);
    initialize(&mut term, short);
    let terminal = term.plan().unwrap();
    assert_eq!((terminal.kind, terminal.token_capacity), (GraphKind::Prefill, 4096));
    assert_eq!(terminal.lanes[0].tokens, 4096);
    assert!(term.plan_requires_feedback(&terminal));
    let tfence = Fence(term.submitted.0 + 1);
    term.commit(&terminal, tfence).unwrap();
    assert!(term.plan().is_none());

    // Single-request pipelining across consecutive nonterminal chunks + mid-flight cancellation.
    let mut single = interactive_engine(1, false);
    let solo = add(&mut single, 1, 16384, 64);
    initialize(&mut single, solo);
    let p1 = single.plan().unwrap();
    assert_eq!((p1.kind, p1.lanes[0].start_position, p1.lanes[0].tokens), (GraphKind::Prefill, 0, 4096));
    assert!(!single.plan_requires_feedback(&p1));
    let f1 = Fence(single.submitted.0 + 1);
    single.commit(&p1, f1).unwrap();
    let p2 = single.plan().unwrap();
    assert_eq!((p2.kind, p2.lanes[0].start_position, p2.lanes[0].tokens), (GraphKind::Prefill, 4096, 4096));
    assert!(!single.plan_requires_feedback(&p2));
    let f2 = Fence(f1.0 + 1);
    single.commit(&p2, f2).unwrap();
    assert!(single.plan().is_none());
    single.cancel(solo).unwrap();
    complete(&mut single, &p1, f1, 0, false);
    complete(&mut single, &p2, f2, 0, false);
    single.assert_idle().unwrap();
}

#[test]
fn decode_waiting_selects_a_smaller_prefill_at_the_efficiency_knee() {
    let mut s = interactive_engine(5, true);
    s.prefill_graphs(&[64, 512, 4096]).unwrap();
    s.configure_policy(PolicyConfig {
        output_token_value: 16.0,
        token_fairness: 0.0,
        delivery_fairness: 0.0,
        decode_age_price: 0.04,
        ..s.policy.clone()
    })
    .unwrap();
    set_cost(&mut s, GraphKind::Prefill, 1, 512, 8 * MS);
    set_cost(&mut s, GraphKind::Prefill, 1, 4096, 62 * MS);
    let prefill = add(&mut s, 1, 32768, 128);
    step(&mut s, 0);
    let decodes: Vec<_> = (2..=5).map(|id| add(&mut s, id, 64, 2048)).collect();
    for h in &decodes {
        let now = s.now_ns;
        let r = s.request_mut(*h).unwrap();
        r.phase = RequestPhase::Decode;
        r.consumed_tokens = 64;
        r.scheduled_consumed = 64;
        r.generated_tokens = 1;
        r.accounting.last_output_ns = Some(now);
        for _ in 0..128 {
            r.acceptance.observe(0, 7, 7, true, None);
        }
    }
    let smaller = s.plan().unwrap();
    assert_eq!(
        (smaller.kind, smaller.token_capacity),
        (GraphKind::Prefill, 512)
    );
    assert_eq!(smaller.lanes[0].request, prefill);
    s.advance_to(s.now_ns + 1000 * MS).unwrap();
    assert_eq!(s.plan().unwrap().kind, GraphKind::Speculative);
    for h in decodes {
        s.cancel(h).unwrap();
    }
    let larger = s.plan().unwrap();
    assert_eq!(
        (larger.kind, larger.token_capacity),
        (GraphKind::Prefill, 4096)
    );
}

#[test]
fn terminal_snapshot_completes_while_another_long_prompt_is_still_prefilling() {
    let mut s = interactive_engine(2, false);
    let short = add(&mut s, 1, 64, 1);
    step(&mut s, 0);
    step(&mut s, 0);
    assert_eq!(s.request(short).unwrap().phase, RequestPhase::Snapshot);
    let long = add(&mut s, 2, 32768, 128);
    let start = s.now_ns;
    while s.request(short).is_ok() && s.now_ns - start < 1000 * MS {
        step(&mut s, 0);
    }
    assert!(s.request(short).is_err());
    assert!(s.request(long).unwrap().consumed_tokens < 32768);
}

#[test]
fn five_and_sixteen_streams_receive_repeated_output_service() {
    for (count, accepted, known_acceptance) in [5, 16].into_iter().flat_map(|n| {
        [0, 3, 7]
            .into_iter()
            .flat_map(move |a| [false, true].map(|k| (n, a, k)))
    }) {
        let mut s = interactive_engine(count, true);
        let handles: Vec<_> = (1..=count as u32)
            .map(|id| add(&mut s, id, 64, 4096))
            .collect();
        if known_acceptance {
            for &h in &handles {
                for _ in 0..128 {
                    s.request_mut(h)
                        .unwrap()
                        .acceptance
                        .observe(0, 7, accepted, true, None);
                }
            }
        }
        let mut first = vec![None; count];
        let mut last = vec![None; count];
        let mut gap = vec![0; count];
        for _ in 0..150 {
            let plan = step(&mut s, accepted);
            if matches!(plan.kind, GraphKind::Prefill | GraphKind::Speculative) {
                for lane in &plan.lanes {
                    let i = handles.iter().position(|h| *h == lane.request).unwrap();
                    first[i].get_or_insert(s.now_ns);
                    if let Some(at) = last[i] {
                        gap[i] = gap[i].max(s.now_ns - at);
                    }
                    last[i] = Some(s.now_ns);
                }
            }
        }
        for (i, at) in last.iter().enumerate() {
            gap[i] = gap[i].max(s.now_ns - at.unwrap_or(0));
        }
        assert!(
            first.iter().all(|t| t.is_some_and(|t| t < 100 * MS)),
            "count={count} accepted={accepted} known={known_acceptance} first={first:?}"
        );
        assert!(
            gap.iter().all(|g| *g < 150 * MS),
            "count={count} accepted={accepted} known={known_acceptance} gaps={gap:?}"
        );
        let before: Vec<_> = handles
            .iter()
            .map(|h| s.request(*h).unwrap().generated_tokens)
            .collect();
        for _ in 0..100 {
            step(&mut s, accepted);
        }
        let progress: Vec<_> = handles
            .iter()
            .enumerate()
            .map(|(i, h)| s.request(*h).unwrap().generated_tokens - before[i])
            .collect();
        assert!(
            *progress.iter().min().unwrap() >= 50,
            "progress={progress:?}"
        );
        assert!(
            progress.iter().max().unwrap() - progress.iter().min().unwrap() <= 8,
            "count={count} accepted={accepted} known={known_acceptance} progress={progress:?}"
        );
    }
}

#[test]
fn delivery_reference_uses_batch_throughput_and_excludes_prefill_only_requests() {
    let mut s = interactive_engine(16, true);
    let handles: Vec<_> = (1..=2).map(|id| add(&mut s, id, 64, 4096)).collect();
    ready(&mut s, &handles);
    let references = |s: &RequestScheduler| {
        let rates = std::array::from_fn(|slot| {
            s.slots
                .get(slot)
                .and_then(|s| s.request.as_ref())
                .and_then(|r| s.service_rates(r).1)
        });
        s.delivery_references(&rates)
    };
    // Both decoders fit in a single batch (b = 2, K = 2): zero excluded wait and full served share.
    assert_eq!(
        references(&s)[handles[0].slot as usize],
        Some(service::DeliveryReference {
            excluded_wait_ms: 0.0,
            served_share: 1.0,
        })
    );
    for id in 3..=16 {
        add(&mut s, id, 32768, 128);
    }
    // Prefill-only requests do not enter the delivery-bearing set K.
    assert_eq!(
        references(&s)[handles[0].slot as usize],
        Some(service::DeliveryReference {
            excluded_wait_ms: 0.0,
            served_share: 1.0,
        })
    );
    // When batch-1 has lower per-delivery cost than batch-2, b = 1 < K = 2 gives positive excluded wait.
    set_cost(&mut s, GraphKind::Speculative, 1, 1, 4 * MS);
    assert_eq!(
        references(&s)[handles[0].slot as usize],
        Some(service::DeliveryReference {
            excluded_wait_ms: 4.0,
            served_share: 0.5,
        })
    );
    set_cost(&mut s, GraphKind::Speculative, 16, 1, MS);
    assert_eq!(
        references(&s)[handles[0].slot as usize],
        Some(service::DeliveryReference {
            excluded_wait_ms: 0.0,
            served_share: 1.0,
        })
    );
    let retained = references(&s);
    s.advance_to(s.now_ns + s.policy.estimate_ttl_ns).unwrap();
    assert_eq!(references(&s), retained);
}

#[test]
fn snapshot_enabling_a_shared_decode_batch_competes_by_the_complete_sequence_cost() {
    let mut s = interactive_engine(16, true);
    let mut handles: Vec<_> = (1..=15).map(|id| add(&mut s, id, 64, 4096)).collect();
    for &h in &handles {
        for _ in 0..128 {
            s.request_mut(h).unwrap().acceptance.observe(0, 7, 7, true, None);
        }
    }
    ready(&mut s, &handles);
    let sixteenth = add(&mut s, 16, 64, 4096);
    for _ in 0..128 {
        s.request_mut(sixteenth)
            .unwrap()
            .acceptance
            .observe(0, 7, 7, true, None);
    }
    handles.push(sixteenth);
    let mut reached = false;
    for _ in 0..200 {
        let decoding = handles
            .iter()
            .filter(|h| s.request(**h).unwrap().phase == RequestPhase::Decode)
            .count();
        let copying = handles
            .iter()
            .filter(|h| s.request(**h).unwrap().phase == RequestPhase::Snapshot)
            .count();
        if decoding == 15 && copying == 1 {
            reached = true;
            break;
        }
        step(&mut s, 7);
    }
    assert!(reached, "expected 15 decoding and 1 copying request");
    let plan = s.plan().unwrap();
    assert_eq!(plan.kind, GraphKind::Snapshot);
    assert_eq!(plan.lanes.len(), 1);
    assert_eq!(plan.estimated_duration_ns(), MS / 10);
    let handle = plan.lanes[0].request;
    let tokens = s.request(handle).unwrap().generated_tokens;
    for batch in [1, 2, 4, 6, 8, 12, 16] {
        set_cost(&mut s, GraphKind::Snapshot, batch, 1, 1000 * MS);
    }
    assert_eq!(s.plan().unwrap().kind, GraphKind::Speculative);
    for batch in [1, 2, 4, 6, 8, 12, 16] {
        set_cost(&mut s, GraphKind::Snapshot, batch, 1, MS / 10);
    }
    assert_eq!(step(&mut s, 7).kind, GraphKind::Snapshot);
    assert_eq!(s.request(handle).unwrap().generated_tokens, tokens);
    let batch = s.plan().unwrap();
    assert_eq!(batch.kind, GraphKind::Speculative);
    assert_eq!(batch.lanes.len(), 16);
}

#[test]
fn equally_costly_snapshot_can_finish_one_request_and_enable_another() {
    let mut s = interactive_engine(2, true);
    let terminal = add(&mut s, 1, 64, 1);
    let continuing = add(&mut s, 2, 64, 4096);
    step(&mut s, 7);
    for handle in [terminal, continuing] {
        let plan = s.phase_plan(GraphKind::Prefill, Some(handle));
        let fence = Fence(s.submitted.0 + 1);
        s.commit(&plan, fence).unwrap();
        s.advance_to(s.now_ns + plan.estimated_duration_ns())
            .unwrap();
        complete_timed(
            &mut s,
            &plan,
            fence,
            7,
            true,
            gpu_time(plan.estimated_duration_ns()),
        );
    }
    let plan = s.plan().unwrap();
    assert_eq!(plan.kind, GraphKind::Snapshot);
    assert_eq!(plan.lanes.len(), 2);
    step(&mut s, 7);
    assert!(s.request(terminal).is_err());
    assert_eq!(s.request(continuing).unwrap().phase, RequestPhase::Decode);
    assert_eq!(s.request(continuing).unwrap().generated_tokens, 1);
}

#[test]
fn prerequisite_cohort_accounts_for_ready_batch_mates() {
    let mut s = interactive_engine(16, true);
    s.configure_policy(PolicyConfig {
        token_fairness: 0.0,
        delivery_fairness: 0.0,
        decode_age_price: 0.0,
        ..Default::default()
    })
    .unwrap();
    let execute = |s: &mut RequestScheduler, kind, handle| {
        let plan = s.phase_plan(kind, Some(handle));
        let fence = Fence(s.submitted.0 + 1);
        s.commit(&plan, fence).unwrap();
        s.advance_to(s.now_ns + plan.estimated_duration_ns())
            .unwrap();
        complete_timed(
            s,
            &plan,
            fence,
            7,
            true,
            gpu_time(plan.estimated_duration_ns()),
        );
    };
    let ready_handles: Vec<_> = (1..=14).map(|id| add(&mut s, id, 64, 4096)).collect();
    for &handle in &ready_handles {
        for kind in [GraphKind::Init, GraphKind::Prefill, GraphKind::Snapshot] {
            execute(&mut s, kind, handle);
        }
    }
    for &handle in &ready_handles {
        for _ in 0..128 {
            s.request_mut(handle)
                .unwrap()
                .acceptance
                .observe(0, 7, 7, true, None);
        }
    }
    let decode = add(&mut s, 15, 64, 4096);
    let prefill = s
        .admit(RequestSpec {
            prompt: vec![16; 32768],
            message_boundaries: vec![512],
            conditioning: vec![],
            max_new_tokens: 128,
            grammar_constrained: false,
            prompt_logprobs: false,
            prefill_only: false,
            growable_output: false,
            preserve_message_anchor: false,
            cache_write_policy: Default::default(),
        })
        .unwrap();
    for handle in [decode, prefill] {
        for kind in [GraphKind::Init, GraphKind::Prefill] {
            execute(&mut s, kind, handle);
        }
    }
    for batch in [2, 4, 8, 16] {
        set_cost(&mut s, GraphKind::Snapshot, batch, 1, 1000 * MS);
    }
    let plan = s.plan().unwrap();
    assert_eq!(plan.kind, GraphKind::Snapshot);
    assert_eq!(plan.batch_capacity, 1);
    assert_eq!(plan.lanes[0].request, decode);
}

#[test]
fn invalid_utility_configuration_is_rejected_before_admission() {
    for fraction in [-0.1, 1.1, f64::INFINITY, f64::NAN] {
        assert!(engine(1, false).configure_policy(PolicyConfig {
            checkpoint_extra_work_fraction: fraction, ..Default::default()
        }).is_err());
    }
    for policy in [
        PolicyConfig {
            output_token_value: f64::INFINITY,
            ..Default::default()
        },
        PolicyConfig {
            token_fairness: -1.0,
            ..Default::default()
        },
        PolicyConfig {
            delivery_fairness: f64::NAN,
            ..Default::default()
        },
        PolicyConfig {
            decode_age_price: -1.0,
            ..Default::default()
        },
        PolicyConfig {
            terminal_value: -1.0,
            ..Default::default()
        },
        PolicyConfig {
            terminal_age_price: f64::NAN,
            ..Default::default()
        },
        PolicyConfig {
            terminal_value: f64::INFINITY,
            ..Default::default()
        },
        PolicyConfig {
            adaptation_ms: 0.0,
            ..Default::default()
        },
        PolicyConfig {
            estimate_ttl_ns: 0,
            ..Default::default()
        },
    ] {
        assert!(engine(1, false).configure_policy(policy).is_err());
    }
}

fn mixed_engine(
    active: usize,
    speculative: bool,
    shapes: &[(usize, usize, usize, u64)],
) -> RequestScheduler {
    let mut s = interactive_engine(active, speculative);
    let mut graphs = super::tests::duration_graphs(active);
    for g in &mut graphs {
        g.estimated_duration_ns = s
            .costs
            .duration(g.kind, g.batch_capacity, g.token_capacity)
            .unwrap();
    }
    for &(batch, width, prefill, nanos) in shapes {
        graphs.push(crate::execution::GraphDescriptor { grammar_delivery: false, output_bindings: vec![], tuned_bindings: vec![], confidence_width: 0, draft_tokens: 0, packed_token_capacity: 0,
            name: format!("mixed-{batch}-{prefill}-{width}"),
            kind: GraphKind::Mixed,
            sampling_mode: SamplingMode::General,
            handle: graphs.len() + 1,
            batch_capacity: batch,
            token_capacity: width,
            prefill_capacity: prefill,
            estimated_duration_ns: nanos,
            input_bindings: vec![],
        });
    }
    s.measured_graph_durations(&graphs).unwrap();
    s.mixed_graphs(
        &shapes
            .iter()
            .map(|&(b, w, p, _)| (b, w, p))
            .collect::<Vec<_>>(),
    )
    .unwrap();
    s
}

fn throughput_only(s: &mut RequestScheduler) {
    s.configure_policy(PolicyConfig {
        token_fairness: 0.0,
        delivery_fairness: 0.0,
        decode_age_price: 0.0,
        coalescing_horizon_tokens: 0.0,
        ..Default::default()
    })
    .unwrap();
}

fn initialize(s: &mut RequestScheduler, handle: RequestHandle) {
    let plan = s.phase_plan(GraphKind::Init, Some(handle));
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&plan, fence).unwrap();
    complete(s, &plan, fence, 0, true);
}

#[test]
fn mixed_prefill_exploration_requires_additional_useful_tokens() {
    for prompt_tokens in [0, 17, 512] {
        let mut s = mixed_engine(2, false, &[(2, 1, 64, MS), (2, 1, 512, 0)]);
        throughput_only(&mut s);
        let decoder = add(&mut s, 1, 64, 1024);
        ready(&mut s, &[decoder]);
        if prompt_tokens > 0 {
            let prompt = add(&mut s, 2, prompt_tokens, 128);
            initialize(&mut s, prompt);
        }
        let plan = s.plan().unwrap();
        assert_eq!(plan.kind, GraphKind::Mixed);
        assert_eq!(plan.prefill_capacity(), if prompt_tokens > 64 { 512 } else { 64 });
    }
}

#[test]
fn mixed_prefill_capacity_matches_quoted_work_without_snapshot_storage() {
    for speculative in [false, true] {
        for (prompt_tokens, capacity, missing_duration) in [
            (200, 256, false), (300, 512, false), (1024, 512, false), (200, 128, true),
        ] {
            let width = if speculative { 8 } else { 1 };
            let shapes = [
                (2, width, 128, 128_000),
                (2, width, 256, 256_000),
                (2, width, 512, 512_000),
            ];
            let measured: Vec<_> = shapes.iter().copied()
                .filter(|&(_, _, prefill, _)| !missing_duration || prefill != 256).collect();
            let mut s = mixed_engine(2, speculative, &measured);
            s.mixed_graphs(&shapes.map(|(batch, width, prefill, _)| (batch, width, prefill))).unwrap();
            throughput_only(&mut s);
            s.policy.checkpoint_extra_work_fraction = 0.5;
            let decoder = add(&mut s, 1, 64, 1024);
            ready(&mut s, &[decoder]);
            let mut spec = super::tests::spec(prompt_tokens, 1);
            spec.message_boundaries = vec![100, prompt_tokens];
            let prompt = s.admit(spec).unwrap();
            initialize(&mut s, prompt);
            let before = s.plan().unwrap();
            assert_eq!(before.kind, GraphKind::Mixed);
            assert_eq!((before.prefill_capacity(), before.lanes[1].tokens), (128, 100));
            let mut held = Vec::new();
            while let Some(snapshot) = s.reserve_snapshot(0) {
                held.push(snapshot);
            }
            assert!(!held.is_empty());
            assert!(s.free_snapshots.is_empty());
            let request = s.request(prompt).unwrap();
            assert_eq!(s.estimated_checkpoint_cut(request), Some(100));
            assert_eq!(s.checkpoint_cut(request), Some(prompt_tokens));
            let plan = s.plan().unwrap();
            assert_eq!(plan.kind, GraphKind::Mixed);
            assert_eq!((plan.prefill_capacity(), plan.lanes[1].tokens),
                (capacity, prompt_tokens.min(capacity)));
            assert_eq!((plan.batch_capacity, plan.token_capacity), (2, width));
            assert_eq!(plan.mixed.as_ref().unwrap().prefill_row, Some(1));
            assert_eq!(plan.mixed.as_ref().unwrap().speculative, speculative);
            assert_eq!(plan.lanes[0].request, decoder);
            assert_eq!(plan.lanes[0].tokens, before.lanes[0].tokens);
            assert_eq!(plan.lanes[0].start_position, before.lanes[0].start_position);
            assert_eq!(plan.lanes[1].request, prompt);
            assert_eq!(plan.estimated_duration_ns(), capacity as u64 * 1000);
            assert_eq!(plan.selected_cost.retained_ns, capacity as u64 * 1000);
            assert_eq!(plan.origin, PlanOrigin::Ordinary);
            if missing_duration {
                assert_eq!(plan.selection_value_rate(), before.selection_value_rate());
                continue;
            }
            let output = s.expected_speculative_tokens(s.request(decoder).unwrap(), plan.batch_capacity, plan.lanes[0].tokens);
            let expected = (plan.lanes[1].tokens as f64 + 64.0 * output
                + if prompt_tokens <= 512 { 64.0 } else { 0.0 })
                / (plan.estimated_duration_ns() as f64 / 1e6);
            assert!((plan.selection_value_rate() * plan.selection_log_scale().exp() - expected).abs() < 1e-10);
        }
    }
}

#[test]
fn mixed_value_selects_an_efficiency_knee_and_a_fitting_prompt_tail() {
    for prompt_tokens in [64, 8192] {
        let mut s = mixed_engine(
            2,
            false,
            &[
                (2, 1, 64, 2 * MS),
                (2, 1, 512, 8 * MS),
                (2, 1, 4096, 80 * MS),
            ],
        );
        throughput_only(&mut s);
        let d = add(&mut s, 1, 64, 1024);
        ready(&mut s, &[d]);
        let p = add(&mut s, 2, prompt_tokens, 128);
        initialize(&mut s, p);
        let plan = s.plan().unwrap();
        assert_eq!(plan.kind, GraphKind::Mixed);
        assert_eq!(
            plan.prefill_capacity(),
            if prompt_tokens == 64 { 64 } else { 512 }
        );
        assert_eq!(plan.mixed.as_ref().unwrap().prefill_row, Some(1));
        assert_eq!(plan.lanes[0].request, d);
        assert_eq!(plan.lanes[0].tokens, 1);
        assert_eq!(plan.lanes[1].request, p);
        assert_eq!(plan.lanes[1].tokens, plan.prefill_capacity());
        let expected =
            (plan.lanes[1].tokens as f64 + 64.0 + if prompt_tokens == 64 { 64.0 } else { 0.0 })
                / (plan.estimated_duration_ns() as f64 / 1e6);
        assert!(
            (plan.selection_value_rate() * plan.selection_log_scale().exp() - expected).abs()
                < 1e-10
        );
    }
}

#[test]
fn mixed_shapes_can_win_with_either_phase_unoccupied() {
    let mut s = mixed_engine(2, false, &[(2, 1, 4096, MS)]);
    throughput_only(&mut s);
    let p = add(&mut s, 1, 8192, 1024);
    initialize(&mut s, p);
    let plan = s.plan().unwrap();
    assert_eq!(plan.kind, GraphKind::Mixed);
    assert_eq!(plan.lanes.len(), 1);
    assert_eq!(plan.lanes[0].tokens, 4096);
    assert_eq!(plan.mixed.as_ref().unwrap().prefill_row, Some(0));
    ready(&mut s, &[p]);
    let plan = s.plan().unwrap();
    assert_eq!(plan.kind, GraphKind::Mixed);
    assert_eq!(plan.lanes.len(), 1);
    assert_eq!(plan.mixed.as_ref().unwrap().prefill_row, None);
    assert_eq!(plan.lane_kind(0), GraphKind::Decode);
}

#[test]
fn mixed_prefill_and_verification_commit_distinct_progress_and_reject_bad_records_atomically() {
    let mut s = mixed_engine(2, true, &[(2, 8, 512, MS)]);
    let d = add(&mut s, 1, 64, 1024);
    ready(&mut s, &[d]);
    let p = add(&mut s, 2, 8192, 128);
    initialize(&mut s, p);
    let plan = s.plan().unwrap();
    assert_eq!(plan.kind, GraphKind::Mixed);
    assert_eq!(plan.token_capacity, 8);
    let consumed = s.request(d).unwrap().consumed_tokens;
    let output = s.request(d).unwrap().generated_tokens;
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&plan, fence).unwrap();
    assert!(s.plan().is_none());
    let records = completion_records(&s, &plan, fence, 0);
    let mut broken = records.clone();
    broken[p.slot as usize].consumed_tokens -= 1;
    assert!(s.complete(fence, &broken, gpu_time(200 * MS)).is_err());
    assert_eq!(s.request(d).unwrap().consumed_tokens, consumed);
    assert_eq!(s.request(p).unwrap().consumed_tokens, 0);
    assert_eq!(s.estimated_duration_ns(&plan), Some(MS));
    broken = records;
    broken[d.slot as usize]
        .vector
        .as_mut()
        .unwrap()
        .verification_width = 1;
    assert!(s.complete(fence, &broken, gpu_time(200 * MS)).is_err());
    complete_timed(&mut s, &plan, fence, 0, true, gpu_time(2 * MS));
    assert_eq!(s.request(p).unwrap().consumed_tokens, 512);
    assert_eq!(
        s.request(p).unwrap().accounting.committed_prefill_tokens,
        512
    );
    assert_eq!(s.request(p).unwrap().generated_tokens, 0);
    assert_eq!(s.request(d).unwrap().consumed_tokens, consumed + 1);
    assert_eq!(s.request(d).unwrap().generated_tokens, output + 1);
    assert_eq!(
        s.request(d).unwrap().accounting.committed_prefill_tokens,
        64
    );
    assert_eq!(s.request(d).unwrap().pending, 0);
}

#[test]
fn mixed_prompt_tail_publishes_first_output_and_preserves_its_snapshot_boundary() {
    let mut s = mixed_engine(2, true, &[(2, 8, 64, MS)]);
    let d = add(&mut s, 1, 64, 1024);
    ready(&mut s, &[d]);
    let p = add(&mut s, 2, 64, 128);
    initialize(&mut s, p);
    let output = s.request(d).unwrap().generated_tokens;
    let plan = step(&mut s, 3);
    assert_eq!(plan.kind, GraphKind::Mixed);
    let request = s.request(p).unwrap();
    assert_eq!(request.generated_tokens, 1);
    assert_eq!(request.accounting.published_deliveries, 1);
    assert_eq!(request.phase, RequestPhase::Snapshot);
    assert_eq!(
        request.boundary_capture.unwrap().resume,
        RequestPhase::Decode
    );
    assert_eq!(s.request(d).unwrap().generated_tokens, output + 4);
    ready(&mut s, &[p, d]);
    assert!(s.plan().unwrap().lanes.iter().all(|l| l.tokens <= 8));
}

#[test]
fn mixed_cost_observations_and_expiry_are_specific_to_both_token_capacities() {
    let mut s = mixed_engine(
        2,
        true,
        &[(2, 1, 64, MS), (2, 8, 64, 2 * MS), (2, 8, 512, 3 * MS)],
    );
    let make = |width, prefill| ScheduledStep { draft_tokens: 0, packed_token_capacity: 0,
        kind: GraphKind::Mixed,
        batch_capacity: 2,
        token_capacity: width,
        mixed: Some(MixedStep {
            prefill_capacity: prefill,
            prefill_row: None,
            speculative: true,
        }),
        lanes: vec![],
        requires_feedback: true,
    };
    s.advance_to(10 * MS).unwrap();
    s.observe_execution(&make(8, 64), gpu_time(10 * MS));
    assert_eq!(s.estimated_duration_ns(&make(1, 64)), Some(MS));
    assert_eq!(s.estimated_duration_ns(&make(8, 64)), Some(6 * MS));
    assert_eq!(s.estimated_duration_ns(&make(8, 512)), Some(3 * MS));
    s.advance_to(s.policy.estimate_ttl_ns).unwrap();
    assert_eq!(s.estimated_duration_ns(&make(8, 512)), Some(3 * MS));
    assert!(!s.costs.is_fresh(cost::Key::from_step(&make(8, 512))));
    assert_eq!(s.estimated_duration_ns(&make(8, 64)), Some(6 * MS));
    s.advance_to(s.policy.estimate_ttl_ns + 10 * MS).unwrap();
    assert_eq!(s.estimated_duration_ns(&make(8, 64)), Some(6 * MS));
    s.observe_execution(&make(8, 64), gpu_time(MS));
    assert_eq!(s.estimated_duration_ns(&make(8, 64)), Some(MS));
}

#[test]
fn mixed_and_separate_selection_matches_exhaustive_useful_work_per_time() {
    #[derive(Clone, Copy)]
    struct Alternative { kind: u8, mask: u64, prompt: usize, batch: usize, prefill: usize, rate: f64 }
    for seed in 0..16usize {
        let shapes: Vec<_> = [2, 4, 8]
            .into_iter()
            .flat_map(|batch| {
                [64, 512, 4096].into_iter().map(move |p| {
                    (
                        batch,
                        1,
                        p,
                        (3 + (seed * 7 + batch * 3 + p / 64) % 79) as u64 * MS,
                    )
                })
            })
            .collect();
        let mut s = mixed_engine(6, false, &shapes);
        throughput_only(&mut s);
        for slot in 0..6 {
            let prompt = if slot < 2 {
                [64, 129, 320, 900][(seed + slot) % 4]
            } else {
                64
            };
            let h = add(&mut s, slot as u32 + 1, prompt, 1024);
            let r = s.request_mut(h).unwrap();
            if slot < 2 {
                r.phase = RequestPhase::Prefill;
            } else {
                r.phase = RequestPhase::Decode;
                r.consumed_tokens = 64;
                r.scheduled_consumed = 64;
                r.generated_tokens = 1;
            }
        }
        let mut alternatives = Vec::<Alternative>::new();
        let mut consider = |batch: usize, pcap: usize, ns: u64, allow_p: bool, allow_d: bool| {
            let mut best = [None::<Alternative>; 2];
            for mask in 1u64..64 {
                let ps = (mask & 3).count_ones() as usize;
                let ds = (mask & !3).count_ones() as usize;
                if ps > 1 || ps + ds > batch || (!allow_p && ps > 0) || (!allow_d && ds > 0) {
                    continue;
                }
                let mut value = 64.0 * ds as f64;
                let mut prompt_work = 0;
                for slot in 0..2 {
                    if mask & (1 << slot) == 0 {
                        continue;
                    }
                    let prompt = s.slots[slot].request.as_ref().unwrap().prompt_tokens;
                    prompt_work = prompt.min(pcap);
                    value += prompt.min(pcap) as f64 + if prompt <= pcap { 64.0 } else { 0.0 };
                }
                let alternative = Alternative { kind: if allow_p && allow_d { 2 } else { u8::from(allow_p) },
                    mask, prompt: prompt_work, batch, prefill: pcap, rate: value * 1e6 / ns as f64 };
                let entry = &mut best[usize::from(ps != 0)];
                if entry.is_none_or(|old| alternative.rate > old.rate
                    || (alternative.rate == old.rate && (mask.count_ones() > old.mask.count_ones()
                        || (mask.count_ones() == old.mask.count_ones() && mask < old.mask)))) {
                    *entry = Some(alternative);
                }
            }
            alternatives.extend(best.into_iter().flatten());
        };
        for &p in &s.prefill_catalog {
            consider(
                1,
                p,
                s.costs.duration(GraphKind::Prefill, 1, p).unwrap(),
                true,
                false,
            );
        }
        for b in [1, 2, 4, 8] {
            consider(
                b,
                0,
                s.costs.duration(GraphKind::Decode, b, 1).unwrap(),
                false,
                true,
            );
        }
        for &(b, _, p, t) in &shapes {
            consider(b, p, t, true, true);
        }
        let expected = alternatives.iter().filter(|candidate| !alternatives.iter().any(|other| {
            other.kind == candidate.kind && other.mask == candidate.mask && other.prompt == candidate.prompt
                && other.batch <= candidate.batch && other.prefill <= candidate.prefill
                && (other.batch < candidate.batch || other.prefill < candidate.prefill)
        })).map(|candidate| candidate.rate).fold(0.0f64, f64::max);
        let plan = s.plan().unwrap();
        let actual = plan.selection_value_rate() * plan.selection_log_scale().exp();
        assert!(
            (actual - expected).abs() < 1e-9,
            "seed {seed}: {actual} != {expected}; {plan:?}"
        );
        assert_eq!(
            plan.lanes
                .iter()
                .enumerate()
                .filter(|(row, _)| plan.lane_kind(*row) == GraphKind::Prefill)
                .count(),
            usize::from(
                plan.kind == GraphKind::Prefill
                    || plan.mixed.as_ref().is_some_and(|m| m.prefill_row.is_some())
            )
        );
    }
}

#[test]
fn mixed_catalog_completes_common_concurrent_workloads_without_decode_starvation() {
    for (prefills, decoders, accepted) in [
        (2, 0, 0),
        (1, 1, 0),
        (1, 1, 7),
        (1, 4, 3),
        (1, 5, 3),
        (0, 2, 0),
        (0, 2, 7),
        (0, 16, 3),
    ] {
        let active: usize = prefills + decoders;
        let mut shapes = Vec::new();
        for b in [2, 4, 6, 8, 12, 16, 24, 32, 64]
            .into_iter()
            .filter(|b| *b <= active.next_power_of_two())
        {
            for p in [64, 512, 4096] {
                for w in [1, 3, 8] {
                    let decode = match w {
                        1 => 15 * MS,
                        3 => 17_300_000,
                        _ => 30 * MS,
                    } + 2 * (b as u64 - 2) * MS;
                    shapes.push((b, w, p, (2 * MS + p as u64 * MS / 64 + decode) * 4 / 5));
                }
            }
        }
        let mut s = mixed_engine(active, true, &shapes);
        let handles: Vec<_> = (0..active)
            .map(|i| {
                add(
                    &mut s,
                    i as u32 + 1,
                    if i < prefills { 32768 } else { 64 },
                    128,
                )
            })
            .collect();
        let mut maximum_gap = 0;
        let mut launches = 0;
        while s.slots.iter().any(|slot| slot.request.is_some()) && launches < 20_000 {
            step(&mut s, accepted);
            launches += 1;
            for &h in &handles {
                if let Ok(r) = s.request(h) {
                    if r.generated_tokens < r.max_new_tokens {
                        if let Some(last) = r.accounting.last_output_ns {
                            maximum_gap = maximum_gap.max(s.now_ns - last);
                        }
                    }
                }
            }
        }
        assert_eq!(
            s.slots.iter().filter(|slot| slot.request.is_some()).count(),
            0,
            "prefills={prefills}, decoders={decoders}, accepted={accepted}"
        );
        assert!(
            maximum_gap < 1000 * MS,
            "prefills={prefills}, decoders={decoders}, accepted={accepted}, gap={maximum_gap}"
        );
    }
}

#[test]
fn mixed_prerequisite_values_a_new_prompt_with_ready_decoders() {
    let mut s = mixed_engine(2, false, &[(2, 1, 512, MS)]);
    throughput_only(&mut s);
    let d = add(&mut s, 1, 64, 1024);
    ready(&mut s, &[d]);
    let p = add(&mut s, 2, 8192, 128);
    let plan = s.plan().unwrap();
    assert_eq!(plan.kind, GraphKind::Init);
    assert_eq!(plan.lanes[0].request, p);
    let expected = (512.0 + 64.0) / 1.1;
    assert!(
        (plan.selection_value_rate() * plan.selection_log_scale().exp() - expected).abs() < 1e-9
    );
    assert_eq!(plan.estimated_duration_ns(), MS / 10);
    step(&mut s, 0);
    let plan = s.plan().unwrap();
    assert_eq!(plan.kind, GraphKind::Mixed);
    assert_eq!(plan.lanes.len(), 2);
}

#[test]
fn mixed_verification_width_reserves_state_even_when_separate_graphs_are_narrower() {
    let mut s = interactive_engine(2, true);
    s.speculative_graphs(&[(1, 1), (2, 1)]).unwrap();
    assert_eq!(s.execution_width(), 1);
    s.mixed_graphs(&[(2, 8, 512)]).unwrap();
    assert_eq!(s.execution_width(), 8);
    assert_eq!(s.execution_rows(), 8);
    assert!(s.fixed_speculative_width(Some(1)).is_err());
    assert!(s.enable_speculation(&[]).is_err());
    let first = add(&mut s, 1, 65, 128);
    let second = add(&mut s, 2, 65, 128);
    assert_eq!(
        s.request(second).unwrap().state_slot.0 - s.request(first).unwrap().state_slot.0,
        8
    );
}

#[test]
fn stale_mixed_catalog_preserves_retained_useful_value_selection() {
    let mut s = mixed_engine(
        4,
        true,
        &[(4, 1, 64, MS), (4, 3, 512, MS), (4, 8, 4096, MS)],
    );
    let decoders: Vec<_> = (1..=3).map(|id| add(&mut s, id, 64, 1024)).collect();
    ready(&mut s, &decoders);
    let p = add(&mut s, 4, 8192, 128);
    initialize(&mut s, p);
    s.advance_to(s.now_ns + s.policy.estimate_ttl_ns).unwrap();
    let plan = s.plan().unwrap();
    assert_eq!(plan.kind, GraphKind::Mixed);
    assert_eq!(
        (
            plan.batch_capacity,
            plan.prefill_capacity(),
            plan.token_capacity
        ),
        (4, 4096, 8)
    );
    assert_eq!(plan.estimated_duration_ns(), MS);
    assert_eq!(plan.origin, PlanOrigin::Ordinary);
    assert_eq!(plan.lanes.len(), 4);
    assert_eq!(plan.lanes.last().unwrap().tokens, 4096);
}

#[test]
fn mixed_cancellation_keeps_other_rows_live_and_retires_pages_only_after_completion() {
    let mut s = mixed_engine(2, true, &[(2, 8, 512, MS)]);
    let d = add(&mut s, 1, 64, 1024);
    ready(&mut s, &[d]);
    let p = add(&mut s, 2, 8192, 128);
    initialize(&mut s, p);
    let plan = s.plan().unwrap();
    assert_eq!(plan.kind, GraphKind::Mixed);
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&plan, fence).unwrap();
    let records = completion_records(&s, &plan, fence, 3);
    let free = s.free_pages.len();
    let output = s.request(d).unwrap().generated_tokens;
    s.cancel(p).unwrap();
    assert_eq!(s.free_pages.len(), free);
    assert!(
        s.admit(RequestSpec {
            prompt: vec![3; 64],
            message_boundaries: vec![],
            conditioning: vec![],
            max_new_tokens: 128,
            grammar_constrained: false,
            prompt_logprobs: false,
            prefill_only: false,
            growable_output: false,
            preserve_message_anchor: false,
            cache_write_policy: Default::default(),
        })
        .is_err()
    );
    let generated = s.complete(fence, &records, gpu_time(MS)).unwrap();
    assert_eq!(generated.len(), 4);
    assert!(generated.iter().all(|t| t.request == d));
    assert_eq!(s.request(d).unwrap().generated_tokens, output + 4);
    assert!(s.free_pages.len() > free);
    let replacement = add(&mut s, 3, 64, 128);
    assert_eq!(replacement.slot, p.slot);
    assert_ne!(replacement.generation, p.generation);
    assert_eq!(
        s.request(replacement)
            .unwrap()
            .accounting
            .committed_prefill_tokens,
        0
    );
}

#[test]
fn refresh_skips_infeasible_ages_and_resolves_the_oldest_feasible_utility_group() {
    let mut s = engine(1, true);
    let h = add(&mut s, 1, 64, 4096);
    ready(&mut s, &[h]);
    let key = |width| cost::Key { drafts: width - 1, kind: GraphKind::Speculative, batch: 1,
        tokens: width, prefill: 0, packed: width };
    let infeasible = cost::Key { drafts: 0, kind: GraphKind::Prefill, batch: 1,
        tokens: 64, prefill: 0, packed: 0 };
    let base = s.now_ns;
    s.advance_to(base + MS).unwrap();
    for width in [2, 4] { set_cost(&mut s, GraphKind::Speculative, 1, width, 100 * MS); }
    s.advance_to(base + 2 * MS).unwrap();
    set_cost(&mut s, GraphKind::Speculative, 1, 1, MS);
    s.advance_to(base + s.policy.estimate_ttl_ns + 2 * MS).unwrap();
    let others: Vec<_> = s.costs.stale_keys()
        .filter(|candidate| ![infeasible, key(1), key(2), key(4)].contains(candidate))
        .map(|candidate| (candidate, s.costs.duration_key(candidate).unwrap())).collect();
    for (candidate, nanos) in others {
        set_cost(&mut s, candidate.kind, candidate.batch, candidate.tokens, nanos);
    }
    set_cost(&mut s, GraphKind::Speculative, 1, 8, MS / 10);
    assert_eq!(s.plan().unwrap().token_capacity, 8);
    assert!(s.costs.refresh_order(infeasible) < s.costs.refresh_order(key(2)));
    assert!(s.costs.refresh_order(key(2)) < s.costs.refresh_order(key(1)));
    s.refresh.credit_ns = refresh::CREDIT_CAP_NS;
    assert_eq!(s.plan().unwrap().origin, PlanOrigin::RefreshStart(key(4)));
    s.costs.record_attempt(key(4));
    assert_eq!(s.plan().unwrap().origin, PlanOrigin::RefreshStart(key(2)));
}

#[test]
fn refresh_commit_rechecks_credit_and_freezes_physical_cost_context() {
    let mut s = engine(2, false);
    let a = add(&mut s, 1, 64, 4096);
    let b = add(&mut s, 2, 64, 4096);
    ready(&mut s, &[a, b]);
    s.advance_to(s.now_ns + s.policy.estimate_ttl_ns).unwrap();
    let mut first = s.phase_plan(GraphKind::Decode, Some(a));
    let key = cost::Key::from_step(&first);
    first.origin = PlanOrigin::RefreshStart(key);
    let mut saved = s.phase_plan(GraphKind::Decode, Some(b));
    saved.origin = PlanOrigin::RefreshStart(key);
    s.refresh.credit_ns = refresh::CREDIT_CAP_NS;
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&first, fence).unwrap();
    let context = s.submitted_timing(fence).unwrap();
    assert_eq!(context.retained_ns, MS);
    assert_eq!(context.freshness, CostFreshness::Stale);
    assert_eq!(context.origin, TimingOrigin::Refresh);
    assert_eq!(context.credit_ns, refresh::CREDIT_CAP_NS);
    assert!(s.submitted_step(fence).unwrap().requires_feedback);
    let mut timing = gpu_time(8 * MS);
    timing.gpu_ns[15] = Some(9 * MS);
    timing.wall_ns = 12 * MS;
    s.advance_to(s.now_ns + timing.wall_ns).unwrap();
    complete_timed(&mut s, &first, fence, 0, false, timing);
    assert_eq!(s.refresh_credit_ns(), -7_000_000.0);
    assert!(!s.refresh.active());
    let order = s.costs.refresh_order(key);
    let pending = s.request(b).unwrap().pending;
    assert!(s.commit(&saved, Fence(fence.0 + 1)).is_err());
    assert_eq!(s.costs.refresh_order(key), order);
    assert_eq!(s.request(b).unwrap().pending, pending);
    assert_eq!(s.refresh_credit_ns(), -7_000_000.0);
    assert_eq!(s.submitted, fence);
}

#[test]
fn invalid_refresh_timing_pays_isolated_wall_time_once_without_refreshing_cost() {
    let mut s = engine(1, false);
    let h = add(&mut s, 1, 1, 4096);
    ready(&mut s, &[h]);
    s.advance_to(s.now_ns + s.policy.estimate_ttl_ns).unwrap();
    let mut plan = s.phase_plan(GraphKind::Decode, Some(h));
    let key = cost::Key::from_step(&plan);
    plan.origin = PlanOrigin::RefreshStart(key);
    s.refresh.credit_ns = refresh::CREDIT_CAP_NS;
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&plan, fence).unwrap();
    let records = completion_records(&s, &plan, fence, 0);
    let before = s.costs.observation(key);
    let timing = ExecutionTiming { wall_ns: 100 * MS, queued: true, ..Default::default() };
    assert!(s.complete(fence, &records, timing).is_err());
    assert_eq!(s.refresh_credit_ns(), refresh::CREDIT_CAP_NS);
    assert!(s.submitted_step(fence).is_ok());
    s.advance_to(s.now_ns + timing.wall_ns).unwrap();
    s.complete(fence, &records, ExecutionTiming { queued: false, ..timing }).unwrap();
    assert_eq!(s.refresh_credit_ns(), -95_000_000.0);
    assert_eq!(s.costs.observation(key), before);
    assert!(s.complete(fence, &records, timing).is_err());
    assert_eq!(s.refresh_credit_ns(), -95_000_000.0);
    s.assert_idle().unwrap();
    assert_eq!(s.refresh_credit_ns(), -95_000_000.0);
}

#[test]
fn ordinary_income_excludes_queued_wall_wait_and_idle_retains_credit_while_abort_discards_positive() {
    let mut s = engine(2, false);
    let a = add(&mut s, 1, 64, 4096);
    let b = add(&mut s, 2, 64, 4096);
    ready(&mut s, &[a, b]);
    s.refresh.credit_ns = 0.0;
    s.refresh.acceptance_credit_ns = 0.0;
    let first = s.phase_plan(GraphKind::Decode, Some(a));
    let second = s.phase_plan(GraphKind::Decode, Some(b));
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&first, fence).unwrap();
    s.commit(&second, Fence(fence.0 + 1)).unwrap();
    assert!(s.assert_idle().is_err());
    let frozen = s.submitted_timing(Fence(fence.0 + 1)).unwrap();
    let mut timing = gpu_time(10 * MS);
    timing.wall_ns = 50 * MS;
    complete_timed(&mut s, &first, fence, 0, false, timing);
    assert_eq!(s.submitted_timing(Fence(fence.0 + 1)).unwrap().retained_ns, frozen.retained_ns);
    timing.gpu_ns[15] = Some(20 * MS);
    timing.wall_ns = 200 * MS;
    timing.queued = true;
    complete_timed(&mut s, &second, Fence(fence.0 + 1), 0, false, timing);
    let earned = 70_000_000.0 * 0.002 / 0.998;
    let acceptance_earned = 70_000_000.0 * 0.01 / 0.99;
    assert!((s.refresh_credit_ns() - earned).abs() < 1e-8);
    assert!((s.acceptance_credit_ns() - acceptance_earned).abs() < 1e-8);
    s.assert_idle().unwrap();
    assert!((s.refresh_credit_ns() - earned).abs() < 1e-8);
    assert!((s.acceptance_credit_ns() - acceptance_earned).abs() < 1e-8);
    s.refresh.abort();
    assert_eq!(s.refresh_credit_ns(), 0.0);
    assert_eq!(s.acceptance_credit_ns(), 0.0);
    s.refresh.credit_ns = -5_000_000.0;
    s.refresh.acceptance_credit_ns = -4_000_000.0;
    s.refresh.abort();
    assert_eq!(s.refresh_credit_ns(), -5_000_000.0);
    assert_eq!(s.acceptance_credit_ns(), -4_000_000.0);
}

#[test]
fn saved_fresh_plans_gain_a_physical_staleness_feedback_barrier_at_commit() {
    // Already-measured ordinary Decode plans refresh expired TTL estimates asynchronously from
    // queued CUDA event timing (`timing.gpu_ns`), while state-lifecycle plans (such as Init)
    // and probes still enforce a staleness barrier at commit.
    let mut s = engine(2, false);
    let a = add(&mut s, 1, 64, 4096);
    let b = add(&mut s, 2, 64, 4096);
    ready(&mut s, &[a, b]);
    let first = s.phase_plan(GraphKind::Decode, Some(a));
    let second = s.phase_plan(GraphKind::Decode, Some(b));
    assert!(!first.requires_feedback);
    s.advance_to(s.now_ns + s.policy.estimate_ttl_ns).unwrap();
    // Ordinary measured Decode stays pipelined past TTL expiry and refreshes asynchronously.
    assert!(!s.plan_requires_feedback(&first));
    assert!(!s.plan_requires_empty_queue(&first));
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&first, fence).unwrap();
    assert!(!s.submitted_step(fence).unwrap().requires_feedback);
    assert_eq!(s.submitted_timing(fence).unwrap().freshness, CostFreshness::Fresh);
    s.commit(&second, Fence(fence.0 + 1)).unwrap();
    // Completing the queued Decode refreshes its cost table entry back to fresh.
    let mut timing = gpu_time(10 * MS);
    timing.queued = true;
    complete_timed(&mut s, &first, fence, 0, false, timing);
    assert!(s.costs.is_fresh(cost::Key::from_step(&first)));
    complete_timed(&mut s, &second, Fence(fence.0 + 1), 0, false, timing);

    // Conversely, a saved Init plan is a feedback step that chains behind a slot-disjoint
    // in-flight Decode only while its cost is fresh; once stale, it requires an empty queue.
    let mut s2 = engine(2, false);
    let d = add(&mut s2, 1, 64, 4096);
    ready(&mut s2, &[d]);
    let w = add(&mut s2, 2, 64, 4096);
    let saved_init = s2.phase_plan(GraphKind::Init, Some(w));
    assert!(s2.plan_requires_feedback(&saved_init));
    let f_dec = Fence(s2.submitted.0 + 1);
    let dec = s2.phase_plan(GraphKind::Decode, Some(d));
    s2.commit(&dec, f_dec).unwrap();
    assert!(
        !s2.plan_requires_empty_queue(&saved_init),
        "fresh slot-disjoint Init may chain behind an in-flight Decode"
    );
    s2.advance_to(s2.now_ns + s2.policy.estimate_ttl_ns).unwrap();
    assert!(
        s2.plan_requires_empty_queue(&saved_init),
        "stale Init must require an empty queue at commit"
    );
    assert!(
        s2.commit(&saved_init, Fence(f_dec.0 + 1)).is_err(),
        "stale saved Init must be rejected behind an in-flight Decode"
    );
}

#[test]
fn initial_unknown_graph_completions_neither_earn_nor_spend_refresh_credit() {
    let mut s = cold_engine(1, false);
    add(&mut s, 1, 64, 64);
    for _ in 0..3 {
        let plan = measured_step(&mut s, 10 * MS, 0);
        assert_eq!(plan.origin, PlanOrigin::Discovery);
        assert_eq!(s.refresh_credit_ns(), 0.0);
        assert!(!s.refresh.active());
    }
}

#[test]
fn refresh_funding_requires_earned_credit_and_accounts_for_repeated_attempts_and_idle() {
    let mut s = engine(2, false);
    let h = add(&mut s, 1, 64, 4096);
    ready(&mut s, &[h]);
    set_cost(&mut s, GraphKind::Decode, 1, 1, 10 * MS);
    set_cost(&mut s, GraphKind::Decode, 2, 1, 100 * MS);
    s.refresh.credit_ns = 0.0;
    s.assert_idle().unwrap();
    s.advance_to(s.now_ns + s.policy.estimate_ttl_ns).unwrap();
    let ordinary = |s: &mut RequestScheduler, duration| {
        let plan = measured_step(s, duration, 0);
        assert_eq!(plan.origin, PlanOrigin::Ordinary);
        assert_eq!((plan.kind, plan.batch_capacity), (GraphKind::Decode, 1));
    };
    ordinary(&mut s, 10 * MS);
    let retained = s.refresh_credit_ns();
    assert!(retained > 0.0);
    s.assert_idle().unwrap();
    assert_eq!(s.refresh_credit_ns(), retained);

    let mut ordinary_ns = 10 * MS;
    for _ in 0..248 {
        ordinary(&mut s, 10 * MS);
        ordinary_ns += 10 * MS;
    }
    ordinary(&mut s, 4 * MS);
    ordinary_ns += 4 * MS;
    assert!(s.refresh_credit_ns() < refresh::CREDIT_CAP_NS);
    assert_eq!(s.plan().unwrap().origin, PlanOrigin::Ordinary);
    ordinary(&mut s, MS);
    ordinary_ns += MS;
    assert_eq!(s.refresh_credit_ns(), refresh::CREDIT_CAP_NS);

    let first = s.plan().unwrap();
    let key = cost::Key::from_step(&first);
    assert_eq!(first.origin, PlanOrigin::RefreshStart(key));
    assert_eq!((first.kind, first.batch_capacity), (GraphKind::Decode, 2));
    let before = s.costs.observation(key);
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&first, fence).unwrap();
    s.advance_to(s.now_ns + 8 * MS).unwrap();
    complete_timed(&mut s, &first, fence, 0, false,
        ExecutionTiming { wall_ns: 8 * MS, ..Default::default() });
    assert_eq!(s.costs.observation(key), before);
    assert_eq!(s.refresh_credit_ns(), -3_000_000.0);
    assert!(!s.refresh.active());
    let mut refresh_ns = 8 * MS;
    assert!(refresh_ns as f64 <= ordinary_ns as f64 * 0.002 / 0.998 + (8 * MS) as f64);
    s.assert_idle().unwrap();
    s.advance_to(s.now_ns + s.policy.estimate_ttl_ns).unwrap();
    assert_eq!(s.refresh_credit_ns(), -3_000_000.0);

    for _ in 0..399 {
        ordinary(&mut s, 10 * MS);
        ordinary_ns += 10 * MS;
    }
    assert!(s.refresh_credit_ns() < refresh::CREDIT_CAP_NS);
    assert_eq!(s.plan().unwrap().origin, PlanOrigin::Ordinary);
    ordinary(&mut s, 2 * MS);
    ordinary_ns += 2 * MS;
    assert_eq!(s.refresh_credit_ns(), refresh::CREDIT_CAP_NS);
    let second = measured_step(&mut s, 20 * MS, 0);
    assert_eq!(second.origin, PlanOrigin::RefreshStart(key));
    refresh_ns += 20 * MS;
    assert_eq!(s.refresh_credit_ns(), -15_000_000.0);
    assert!(!s.refresh.active());
    assert!(refresh_ns as f64 <= ordinary_ns as f64 * 0.002 / 0.998 + (20 * MS) as f64);
    assert!((s.refresh_credit_ns()
        - (ordinary_ns as f64 * 0.002 / 0.998 - refresh_ns as f64)).abs() < 1e-6);
    s.assert_idle().unwrap();
    assert_eq!(s.refresh_credit_ns(), -15_000_000.0);
}

#[test]
fn acceptance_learning_escapes_width_one_and_pays_for_complete_rounds() {
    let mut s = engine(1, true);
    let handle = add(&mut s, 1, 64, 4096);
    ready(&mut s, &[handle]);
    for width in 1..=8 { set_cost(&mut s, GraphKind::Speculative, 1, width, (9 + width as u64) * MS); }
    let generated = s.request(handle).unwrap().generated_tokens;
    for _ in 0..256 {
        s.request_mut(handle).unwrap().acceptance.observe(
            generated, 7, 0, true, None);
    }
    s.refresh.acceptance_credit_ns = 0.0;
    assert_eq!(s.plan().unwrap().token_capacity, 1);
    let mut ordinary_ns = 0;
    let mut probe_charge_ns = 0;
    let mut max_probe_charge_ns = 0;
    let mut recovered = false;
    for _ in 0..1800 {
        let plan = s.plan().unwrap();
        let duration = plan.estimated_duration_ns();
        if let PlanOrigin::AcceptanceStart(baseline_ns) = plan.origin {
            let charge = duration.saturating_sub(baseline_ns).max(duration.min(refresh::CREDIT_CAP_NS as u64));
            probe_charge_ns += charge;
            max_probe_charge_ns = max_probe_charge_ns.max(charge);
        } else {
            ordinary_ns += duration;
        }
        let accepted = if s.request(handle).unwrap().generated_tokens < generated + 512 { 0 } else { 7 };
        if accepted == 7 && plan.origin == PlanOrigin::Ordinary && plan.token_capacity >= 6 {
            recovered = true;
        }
        step(&mut s, accepted);
        assert!(probe_charge_ns as f64 <= ordinary_ns as f64 * 0.01 / 0.99 + max_probe_charge_ns as f64 + 1.0);
        if recovered { break; }
    }
    assert!(recovered, "an improved request must escape width one");
    assert!(probe_charge_ns > 0);
}

#[test]
fn width_one_wakeup_probe_ranks_by_optimistic_value_rate_and_respects_guards() {
    let mut s = engine(1, true);
    s.configure_policy(PolicyConfig::throughput()).unwrap();
    let handle = add(&mut s, 1, 64, 4096);
    ready(&mut s, &[handle]);
    let generated = s.request(handle).unwrap().generated_tokens;
    for _ in 0..256 {
        s.request_mut(handle)
            .unwrap()
            .acceptance
            .observe(generated, 7, 0, true, None);
    }

    // Width 1 wins both ordinary and optimistic selection so the UCB branch returns None.
    // Width 4 has strictly higher optimistic ValueRate than narrower width 2.
    set_cost(&mut s, GraphKind::Speculative, 1, 1, 10 * MS);
    set_cost(&mut s, GraphKind::Speculative, 1, 2, 18 * MS);
    set_cost(&mut s, GraphKind::Speculative, 1, 4, 15 * MS);
    for width in [3, 5, 6, 7, 8] {
        set_cost(&mut s, GraphKind::Speculative, 1, width, 30 * MS);
    }

    let (values, age_price, _) = s.lane_values(s.window_remaining().unwrap());
    let mut ordinary_candidates = Vec::new();
    s.candidates(&mut ordinary_candidates, &values, age_price);
    let ordinary_count = s.prune_padding(&mut ordinary_candidates);
    let ordinary = ordinary_candidates[..ordinary_count]
        .iter()
        .copied()
        .max_by(|a, b| a.rate.compare(b.rate))
        .unwrap();
    assert_eq!(ordinary.kind, GraphKind::Speculative);
    assert_eq!((ordinary.draft_tokens, ordinary.capacity), (0, 1));

    let mut optimistic_candidates = Vec::new();
    s.packed_round_candidates(&mut optimistic_candidates, &values, age_price, true);
    assert!(
        optimistic_candidates
            .iter()
            .filter(|c| c.kind == GraphKind::Speculative && c.capacity > 1)
            .all(|c| !c.rate.compare(ordinary.rate).is_gt()),
        "precondition: all wider speculative candidates must have optimistic rate <= ordinary"
    );

    // Fallback selects width 4 over narrower width 2 because width 4 has higher optimistic ValueRate.
    let probe = s.acceptance_probe(ordinary, &values, age_price).unwrap();
    assert_eq!(probe.capacity, 4);

    // Non-speculative or non-width-one ordinary winners must not enter the wakeup fallback.
    let decode_ordinary = Candidate { kind: GraphKind::Decode, ..ordinary };
    assert!(s.acceptance_probe(decode_ordinary, &values, age_price).is_none());
    let wide_ordinary = Candidate { draft_tokens: 1, capacity: 2, ..ordinary };
    assert!(s.acceptance_probe(wide_ordinary, &values, age_price).is_none());

    // eligible_probe requires strictly more remaining output tokens than the probe width.
    let orig_max_new = s.request(handle).unwrap().max_new_tokens;
    s.request_mut(handle).unwrap().max_new_tokens = generated + 4;
    assert_eq!(s.acceptance_probe(ordinary, &values, age_price).unwrap().capacity, 2);
    s.request_mut(handle).unwrap().max_new_tokens = generated + 2;
    assert!(s.acceptance_probe(ordinary, &values, age_price).is_none());
    s.request_mut(handle).unwrap().max_new_tokens = orig_max_new;

    // eligible_probe requires strictly more remaining sequence tokens than the probe width.
    let orig_max_seq = s.limits.max_sequence_tokens;
    let consumed = s.request(handle).unwrap().scheduled_consumed as usize;
    s.limits.max_sequence_tokens = consumed + 4;
    assert_eq!(s.acceptance_probe(ordinary, &values, age_price).unwrap().capacity, 2);
    s.limits.max_sequence_tokens = consumed + 2;
    assert!(s.acceptance_probe(ordinary, &values, age_price).is_none());
    s.limits.max_sequence_tokens = orig_max_seq;

    // Reversing the duration advantage selects width 2 over width 4.
    set_cost(&mut s, GraphKind::Speculative, 1, 2, 13 * MS);
    set_cost(&mut s, GraphKind::Speculative, 1, 4, 25 * MS);
    assert_eq!(s.acceptance_probe(ordinary, &values, age_price).unwrap().capacity, 2);

    // Verify exact ValueRate::compare score tie prefers shorter duration under max_by.
    let shorter = ValueRate { duration_ns: 13 * MS, score: 0.08 };
    let longer = ValueRate { duration_ns: 16 * MS, score: 0.08 };
    assert!(shorter.compare(longer).is_gt());
}

#[test]
fn host_rounds_move_the_population_and_seed_later_requests() {
    let mut s = engine(2, true);
    s.fixed_speculative_width(Some(4)).unwrap();
    let geometric = s.forecasts.population.clone();
    let first = add(&mut s, 1, 64, 4096);
    let mtp = |s: &RequestScheduler, h: RequestHandle| (0..7).map(|depth|
        s.request(h).unwrap().acceptance.prefix_probability(depth).unwrap())
        .collect::<Vec<_>>();
    let prior: Vec<f64> = geometric[..7].iter().map(|&p| f64::from(p)).collect();
    assert_eq!(mtp(&s, first), prior);
    ready(&mut s, &[first]);
    assert_eq!(s.forecasts.population, geometric);
    for _ in 0..64 { step(&mut s, 3); }
    // Width four offers three drafts, all accepted: conditional steps 0..3 warm toward 1
    // from prior weight 4 to cap 64, while unobserved deeper steps keep conditional 0.5.
    let population = s.forecasts.population.clone();
    let mut cond = 0.5f64;
    let mut w = 4.0f64;
    for _ in 0..64 {
        w = (w + 1.0).min(64.0);
        cond += (1.0 - cond) / w;
    }
    for depth in 0..3 {
        let expected = cond.powi(depth as i32 + 1) as f32;
        assert!((population[depth] - expected).abs() < 1e-4, "depth {depth}: {} vs {expected}", population[depth]);
    }
    for depth in 3..population.len() {
        let expected = (population[depth - 1] * 0.5) as f32;
        assert!((population[depth] - expected).abs() < 1e-5, "depth {depth}: {} vs {expected}", population[depth]);
    }
    let second = add(&mut s, 2, 64, 4096);
    let seeded = mtp(&s, second);
    for depth in 0..7 {
        assert!((seeded[depth] - f64::from(population[depth])).abs() < 1e-6, "depth {depth}");
    }
    assert_eq!(s.request(second).unwrap().acceptance.rounds(), 0);
}

/// Plans, commits and completes one speculative round on a live request of a host-estimated scheduler.
fn host_round(s: &mut RequestScheduler, accepted: usize, survival: Option<(RequestHandle, &[f32])>) {
    let plan = s.plan().unwrap();
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&plan, fence).unwrap();
    s.advance_to(s.now_ns + plan.estimated_duration_ns()).unwrap();
    let records = completion_records(s, &plan, fence, accepted);
    let rows = survival.map(|(handle, row)| {
        let mut rows = vec![vec![-1.0f32; 15]; s.limits.request_capacity()];
        rows[handle.slot as usize] = row.to_vec();
        rows
    });
    let output = s.complete_with_survival(fence, &records, gpu_time(plan.estimated_duration_ns()), rows.as_deref()).unwrap();
    for token in output { s.published_output(token.request, fence).unwrap(); }
}

fn moved_weighted(population: f32, weight: &mut f32, observed: f32) -> f32 {
    *weight = (*weight + 1.0).min(64.0);
    population + (observed - population) / *weight
}

#[test]
fn rejected_and_survival_rounds_move_the_population_by_the_observed_values() {
    let mut s = engine(1, true);
    s.fixed_speculative_width(Some(4)).unwrap();
    let handle = add(&mut s, 1, 64, 4096);
    ready(&mut s, &[handle]);
    // Three drafts offered, one accepted, then rejected: depth 0 observes cond=1 (w=1),
    // depth 1 observes cond=0 (w=1), depth 2 has prev_realized=0 so conditional step 2 stays 0.5.
    host_round(&mut s, 1, None);
    let rejected = s.forecasts.population.clone();
    let q0_1 = 0.5 + (1.0 - 0.5) / 5.0; // 0.6
    let q1_1 = 0.5 + (0.0 - 0.5) / 5.0; // 0.4
    let q2_1 = 0.5;
    let exp_rej = [q0_1 as f32, (q0_1 * q1_1) as f32, (q0_1 * q1_1 * q2_1) as f32];
    for depth in 0..3 {
        assert!((rejected[depth] - exp_rej[depth]).abs() < 1e-6, "rejected depth {depth}");
    }
    // The same rejected round with survival feedback: survival-weighted conditional ratios replace 0/1.
    let mut row = [-1.0f32; 15];
    row[..3].copy_from_slice(&[0.9, 0.6, 0.2]);
    host_round(&mut s, 1, Some((handle, &row)));
    let soft = s.forecasts.population.clone();
    let q0_2 = q0_1 + 1.0 * (0.9 - q0_1) / 6.0;
    let w1 = 5.0 + 0.9;
    let q1_2 = q1_1 + 0.9 * ((0.6 / 0.9) - q1_1) / w1;
    let w2 = 4.0 + 0.6;
    let q2_2 = q2_1 + 0.6 * ((0.2 / 0.6) - q2_1) / w2;
    let exp_soft = [q0_2 as f32, (q0_2 * q1_2) as f32, (q0_2 * q1_2 * q2_2) as f32];
    for depth in 0..3 {
        assert!((soft[depth] - exp_soft[depth]).abs() < 1e-6, "soft depth {depth}: {} vs {}", soft[depth], exp_soft[depth]);
    }
    // The request's own profile saw the same two rounds.
    assert_eq!(s.request(handle).unwrap().acceptance.rounds(), 2);
}

/// Completes a round whose request was cancelled in flight, with the lane's record built by `record`.
fn cancelled_lane_round(record: impl Fn(&RequestScheduler, &ScheduledPlan, Fence) -> Vec<CompletionRecord>) {
    let mut s = engine(1, true);
    s.fixed_speculative_width(Some(4)).unwrap();
    let handle = add(&mut s, 1, 64, 4096);
    ready(&mut s, &[handle]);
    let before = s.forecasts.population.clone();
    let plan = s.plan().unwrap();
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&plan, fence).unwrap();
    let records = record(&s, &plan, fence);
    s.cancel(handle).unwrap();
    assert!(s.request(handle).is_err());
    s.complete(fence, &records, gpu_time(MS)).unwrap();
    assert_eq!(s.forecasts.population, before);
}

#[test]
fn a_lane_whose_request_is_gone_leaves_the_population_unchanged() {
    // A full record: the request completed a round with three offered drafts before it was cancelled.
    cancelled_lane_round(|s, plan, fence| completion_records(s, plan, fence, 1));
    // A failed lane: status 3 with a vector that emitted nothing.
    cancelled_lane_round(|s, plan, fence| {
        let mut records = completion_records(s, plan, fence, 0);
        for lane in &plan.lanes {
            let record = &mut records[lane.request.slot as usize];
            let vector = record.vector.as_mut().unwrap();
            (record.status, record.error_code, record.token_id) = (3, 1, -1);
            (vector.emitted_count, vector.accepted_drafts, vector.offered_drafts) = (0, 0, 0);
            vector.tokens.fill(-1);
        }
        records
    });
}

#[test]
fn a_failed_lane_of_a_live_request_leaves_the_population_and_profile_unchanged() {
    let mut s = engine(1, true);
    s.fixed_speculative_width(Some(4)).unwrap();
    let handle = add(&mut s, 1, 64, 4096);
    ready(&mut s, &[handle]);
    let before = s.forecasts.population.clone();
    let plan = s.plan().unwrap();
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&plan, fence).unwrap();
    let request = s.request(handle).unwrap();
    let (consumed, generated) = (request.consumed_tokens as i64, request.generated_tokens as i64);
    let mut records = completion_records(&s, &plan, fence, 0);
    let record = &mut records[handle.slot as usize];
    (record.status, record.error_code, record.token_id) = (3, 1, -1);
    (record.consumed_tokens, record.generated_tokens) = (consumed, generated);
    let vector = record.vector.as_mut().unwrap();
    (vector.emitted_count, vector.accepted_drafts) = (0, 0);
    vector.tokens.fill(-1);
    assert_eq!(vector.offered_drafts, 3);
    s.complete(fence, &records, gpu_time(MS)).unwrap();
    assert_eq!(s.request(handle).unwrap().error_code, Some(1));
    assert_eq!(s.request(handle).unwrap().acceptance.rounds(), 0);
    assert_eq!(s.forecasts.population, before);
}

/// The population after `rounds` fully accepted width-8 host rounds of one request.
fn population_after_full_acceptance(rounds: usize) -> Vec<f32> {
    let mut s = engine(1, true);
    s.fixed_speculative_width(Some(8)).unwrap();
    let handle = add(&mut s, 1, 64, 4096);
    ready(&mut s, &[handle]);
    for _ in 0..rounds { step(&mut s, 7); }
    s.forecasts.population.clone()
}

/// Width of the first round of a new request when the scheduler starts from `population` and picks widths itself.
fn adaptive_width(population: Option<Vec<f32>>) -> usize {
    let mut s = engine(1, true);
    if let Some(population) = population { s.forecasts.population = population; }
    let handle = add(&mut s, 1, 64, 4096);
    ready(&mut s, &[handle]);
    s.plan().unwrap().token_capacity
}

#[test]
fn a_request_admitted_after_high_survival_plans_a_wider_round_than_on_a_fresh_scheduler() {
    // No fixed width in either case: only the request's starting estimate differs.
    let learned = population_after_full_acceptance(300);
    assert!(learned.iter().take(7).all(|&p| p > 0.97), "{learned:?}");
    let fresh = adaptive_width(None);
    let seeded = adaptive_width(Some(learned));
    assert!(seeded > fresh, "seeded width {seeded}, fresh width {fresh}");
}

/// A scheduler whose catalog has host-allocated shapes at every width and one GPU-allocated shape (width 8).
fn mixed_catalog_engine(width: usize) -> RequestScheduler {
    let mut s = joined_round_engine(crate::execution::PrefixAllocation::Gpu);
    s.capabilities.speculative_allocations.push((1, 3, 4, 4, crate::execution::PrefixAllocation::Host));
    s.fixed_speculative_width(Some(width)).unwrap();
    assert!(s.gpu_confidence());
    s
}

fn assert_new_request_keeps_the_geometric_prior(s: &mut RequestScheduler) {
    let handle = add(s, 9, 64, 4096);
    let fresh = speculation::AcceptanceProfile::new(16);
    for depth in 0..15 {
        assert_eq!(s.request(handle).unwrap().acceptance.prefix_probability(depth),
            fresh.prefix_probability(depth), "depth {depth}");
    }
}

#[test]
fn a_catalog_with_host_and_gpu_shapes_is_gpu_confidence_and_moves_the_population_once_per_gpu_round() {
    // A round on a host-allocated shape completes without a sidecar and leaves the population alone.
    let mut s = mixed_catalog_engine(4);
    let handle = add(&mut s, 1, 64, 4096);
    ready(&mut s, &[handle]);
    let geometric = s.forecasts.population.clone();
    let plan = s.plan().unwrap();
    assert_eq!((plan.batch_capacity, plan.token_capacity), (1, 4));
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&plan, fence).unwrap();
    let records = completion_records(&s, &plan, fence, 1);
    s.complete(fence, &records, gpu_time(MS)).unwrap();
    assert_eq!(s.forecasts.population, geometric);
    s.cancel(handle).unwrap();
    assert_new_request_keeps_the_geometric_prior(&mut s);
    // A round on the GPU-allocated shape moves each reported depth once.
    let mut s = mixed_catalog_engine(8);
    let handle = add(&mut s, 1, 64, 4096);
    ready(&mut s, &[handle]);
    let mut expected = s.forecasts.population.clone();
    let mut weights = vec![4.0f32; expected.len()];
    let observed = gpu_confidence_round(&mut s, 0.9);
    assert!(!observed.is_empty());
    for (depth, prefix) in observed.into_iter().enumerate() {
        expected[depth] = moved_weighted(expected[depth], &mut weights[depth], prefix);
    }
    assert_eq!(s.forecasts.population, expected);
    s.cancel(handle).unwrap();
    assert_new_request_keeps_the_geometric_prior(&mut s);
}

/// A GPU-confidence scheduler with one decoding request.
fn gpu_confidence_round(s: &mut RequestScheduler, confidence: f32) -> Vec<f32> {
    let plan = s.plan().unwrap();
    assert_eq!(plan.lanes.len(), 1);
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&plan, fence).unwrap();
    let mut records = completion_records(s, &plan, fence, 0);
    records[plan.lanes[0].request.slot as usize].vector.as_mut().unwrap().offered_drafts = 4;
    s.complete_packed_round(fence, &records, gpu_time(MS), &vec![vec![confidence; 15]; 2]).unwrap();
    // The depths this lane reports confidence for, as joint prefix products.
    let mut prefix = 1.0f32;
    (0..plan.lanes[0].tokens.saturating_sub(1).min(plan.draft_tokens)).map(|_| { prefix *= confidence; prefix }).collect()
}

#[test]
fn gpu_confidence_models_keep_the_geometric_prior_and_one_population_update_per_round() {
    let mut s = joined_round_engine(crate::execution::PrefixAllocation::Gpu);
    let first = add(&mut s, 1, 64, 4096);
    ready(&mut s, &[first]);
    let geometric = s.forecasts.population.clone();
    let mut expected = geometric.clone();
    let mut weights = vec![4.0f32; expected.len()];
    for _ in 0..3 {
        let observed = gpu_confidence_round(&mut s, 0.9);
        assert!(!observed.is_empty());
        for (depth, prefix) in observed.into_iter().enumerate() {
            expected[depth] = moved_weighted(expected[depth], &mut weights[depth], prefix);
        }
        // One update per depth and round from the confidence sidecar; the rejected host outcomes add nothing.
        assert_eq!(s.forecasts.population, expected);
    }
    assert_ne!(s.forecasts.population, geometric);
    let second = add(&mut s, 2, 64, 4096);
    let fresh = speculation::AcceptanceProfile::new(16);
    for depth in 0..15 {
        assert_eq!(s.request(second).unwrap().acceptance.prefix_probability(depth),
            fresh.prefix_probability(depth), "depth {depth}");
    }
}

#[test]
fn survival_feedback_is_transactional_and_replaces_binary_acceptance() {
    let mut s = engine(1, true);
    s.fixed_speculative_width(Some(4)).unwrap();
    let handle = add(&mut s, 1, 64, 128);
    ready(&mut s, &[handle]);
    let plan = s.plan().unwrap();
    assert_eq!(plan.token_capacity, 4);
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&plan, fence).unwrap();
    let records = completion_records(&s, &plan, fence, 0);
    let before = s.request(handle).unwrap().generated_tokens;
    for row in [[0.75, -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1.],
        [0.75, 0.8, 0.25, -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1.], [f32::NAN; 15]] {
        assert!(s.complete_with_survival(fence, &records, gpu_time(MS), Some(&[row.to_vec()])).is_err());
        assert_eq!(s.request(handle).unwrap().generated_tokens, before);
        assert_eq!(s.request(handle).unwrap().acceptance.rounds(), 0);
        assert!(s.submissions.contains_key(&fence));
    }
    let row = [0.75, 0.5, 0.25, -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1., -1.];
    s.complete_with_survival(fence, &records, gpu_time(MS), Some(&[row.to_vec()])).unwrap();
    let request = s.request(handle).unwrap();
    assert_eq!(request.generated_tokens, before + 1);
    assert_eq!(request.acceptance.rounds(), 1);
    assert!(request.acceptance.prefix_probability(0).unwrap() > 0.5);
    assert!(s.complete_with_survival(fence, &records, gpu_time(MS), Some(&[row.to_vec()])).is_err());
    assert_eq!(s.request(handle).unwrap().acceptance.rounds(), 1);
}

fn terminal_snapshot_progress_with_ready_decode(policy: PolicyConfig) {
    let mut s = interactive_engine(2, false);
    s.configure_policy(policy).unwrap();
    let continuing = add(&mut s, 1, 64, 4096);
    let terminal = add(&mut s, 2, 64, 1);
    let execute = |s: &mut RequestScheduler, kind, handle| {
        let plan = s.phase_plan(kind, Some(handle));
        let fence = Fence(s.submitted.0 + 1);
        s.commit(&plan, fence).unwrap();
        s.advance_to(s.now_ns + plan.estimated_duration_ns()).unwrap();
        complete_timed(s, &plan, fence, 0, true, gpu_time(plan.estimated_duration_ns()));
    };
    for handle in [continuing, terminal] {
        execute(&mut s, GraphKind::Init, handle);
    }
    execute(&mut s, GraphKind::Prefill, continuing);
    execute(&mut s, GraphKind::Snapshot, continuing);
    execute(&mut s, GraphKind::Prefill, terminal);
    assert_eq!(s.request(continuing).unwrap().phase, RequestPhase::Decode);
    assert_eq!(s.request(terminal).unwrap().phase, RequestPhase::Snapshot);
    assert_eq!(s.request(terminal).unwrap().generated_tokens, 1);
    assert_eq!(s.request(terminal).unwrap().pending, 0);
    assert_eq!(s.costs.duration(GraphKind::Snapshot, 1, 1), Some(MS / 10));
    assert_eq!(s.costs.duration(GraphKind::Decode, 1, 1), Some(15 * MS));

    // Both requests reached these phases through ordinary completion records.
    // Only the policy chooses subsequent work; the helper retires requests
    // after Finishing, which is also the runtime's terminal-publication gate.
    let start = s.now_ns;
    let mut decode_steps = 0;
    let mut snapshot_steps = 0;
    while s.request(terminal).is_ok() && s.now_ns - start < 1000 * MS {
        match step(&mut s, 0).kind {
            GraphKind::Decode => decode_steps += 1,
            GraphKind::Snapshot => snapshot_steps += 1,
            kind => panic!("unexpected operation while terminal snapshot competes with decode: {kind:?}"),
        }
    }
    eprintln!(
        "terminal snapshot: elapsed_ns={}, decode_steps={decode_steps}, snapshot_steps={snapshot_steps}, terminal_phase={:?}, continuing_generated={}",
        s.now_ns - start,
        s.request(terminal).ok().map(|r| r.phase),
        s.request(continuing).unwrap().generated_tokens,
    );
    assert!(s.request(continuing).unwrap().generated_tokens < 4096);
    assert!(
        s.request(terminal).is_err(),
        "terminal snapshot did not complete within one simulated second while another request continued decoding"
    );
}

#[test]
fn terminal_snapshot_progresses_with_ready_decode_under_balanced_policy() {
    terminal_snapshot_progress_with_ready_decode(PolicyConfig::default());
}

#[test]
fn terminal_snapshot_progresses_with_ready_decode_under_throughput_policy() {
    terminal_snapshot_progress_with_ready_decode(PolicyConfig::throughput());
}

fn execute_phase(s: &mut RequestScheduler, kind: GraphKind, handle: RequestHandle) {
    let plan = s.phase_plan(kind, Some(handle));
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&plan, fence).unwrap();
    s.advance_to(s.now_ns + plan.estimated_duration_ns()).unwrap();
    complete_timed(s, &plan, fence, 0, true, gpu_time(plan.estimated_duration_ns()));
}

#[test]
fn terminal_snapshot_chains_behind_disjoint_decode_and_blocks_following_submissions() {
    let mut s = engine(2, false);
    s.configure_policy(PolicyConfig::throughput()).unwrap();
    let terminal = add(&mut s, 1, 64, 2);
    let continuing = add(&mut s, 2, 64, 4096);
    for handle in [terminal, continuing] {
        for kind in [GraphKind::Init, GraphKind::Prefill, GraphKind::Snapshot] {
            execute_phase(&mut s, kind, handle);
        }
    }
    let finish = s.phase_plan(GraphKind::Decode, Some(terminal));
    assert!(!s.plan_requires_feedback(&finish));
    let a = Fence(s.submitted.0 + 1);
    s.commit(&finish, a).unwrap();
    let other = s.phase_plan(GraphKind::Decode, Some(continuing));
    assert!(!s.plan_requires_feedback(&other));
    let b = Fence(a.0 + 1);
    s.commit(&other, b).unwrap();
    complete_timed(&mut s, &finish, a, 0, true, gpu_time(MS));
    assert_eq!(s.request(terminal).unwrap().phase, RequestPhase::Snapshot);
    assert_eq!(s.submissions.len(), 1);
    // Disjoint-slot terminal Snapshot chains directly behind in-flight Decode (`continuing`)
    // without draining the pipeline, while still blocking any further submission behind it.
    let publications = s.stats().snapshot_publications;
    let plan = s.plan().unwrap();
    assert_eq!(plan.kind, GraphKind::Snapshot);
    assert_eq!(plan.lanes[0].request, terminal);
    assert!(s.plan_requires_feedback(&plan));
    assert!(!s.plan_requires_empty_queue(&plan));
    let c = Fence(b.0 + 1);
    s.commit(&plan, c).unwrap();
    assert_eq!(s.submissions.len(), 2);
    assert!(s.plan().is_none(), "terminal Snapshot still blocks following submissions");
    complete_timed(&mut s, &other, b, 0, true, gpu_time(MS));
    assert_eq!(s.request(terminal).unwrap().phase, RequestPhase::Snapshot);
    assert_eq!(s.stats().snapshot_publications, publications);
    assert!(s.plan().is_none(), "pending Snapshot blocks following submissions until completion");
    complete_timed(&mut s, &plan, c, 0, true, gpu_time(MS / 10));
    assert!(s.request(terminal).is_err());
    assert_eq!(s.stats().snapshot_publications, publications + 1);
    assert_eq!(s.plan().unwrap().kind, GraphKind::Decode);
}

#[test]
fn terminal_snapshot_batch_includes_other_ready_checkpoints() {
    let mut s = engine(4, false);
    s.configure_policy(PolicyConfig::throughput()).unwrap();
    let handles = [add(&mut s, 1, 64, 1), add(&mut s, 2, 64, 1),
        add(&mut s, 3, 64, 1), add(&mut s, 4, 64, 4096)];
    for handle in handles {
        execute_phase(&mut s, GraphKind::Init, handle);
        execute_phase(&mut s, GraphKind::Prefill, handle);
    }
    let plan = s.plan().unwrap();
    assert_eq!(plan.kind, GraphKind::Snapshot);
    assert_eq!(plan.batch_capacity, 4);
    assert_eq!(plan.lanes.len(), 4);
    step(&mut s, 0);
    assert!(handles[..3].iter().all(|h| s.request(*h).is_err()));
    assert_eq!(s.request(handles[3]).unwrap().phase, RequestPhase::Decode);
}

#[test]
fn terminal_snapshot_publishes_exact_partial_page_for_shared_cache_geometries() {
    for (page_tokens, state_rows) in [(64, None), (128, Some(1)), (256, Some(3))] {
        let mut s = engine_with_geometry(4, false, page_tokens, state_rows);
        s.configure_policy(PolicyConfig::throughput()).unwrap();
        let terminal = add(&mut s, 1, page_tokens + 1, 1);
        let continuing = add(&mut s, 2, 64, 4096);
        for handle in [terminal, continuing] {
            execute_phase(&mut s, GraphKind::Init, handle);
            while s.request(handle).unwrap().phase == RequestPhase::Prefill {
                execute_phase(&mut s, GraphKind::Prefill, handle);
            }
        }
        assert_eq!(s.request(terminal).unwrap().phase, RequestPhase::Snapshot);
        let plan = s.plan().unwrap();
        assert_eq!(plan.kind, GraphKind::Snapshot);
        let publications = s.stats().snapshot_publications;
        let fence = Fence(s.submitted.0 + 1);
        s.commit(&plan, fence).unwrap();
        let spec = RequestSpec { prompt: vec![1; page_tokens + 1], message_boundaries: vec![],
            conditioning: vec![], max_new_tokens: 1, grammar_constrained: false,
            prompt_logprobs: false, prefill_only: false, growable_output: false, preserve_message_anchor: false, cache_write_policy: Default::default() };
        assert_eq!(s.plan_admission(&spec).unwrap().resident_tokens(), 0);
        assert_eq!(s.stats().snapshot_publications, publications);
        complete_timed(&mut s, &plan, fence, 0, true, gpu_time(MS / 10));
        assert!(s.request(terminal).is_err());
        assert_eq!(s.plan_admission(&spec).unwrap().resident_tokens(), (page_tokens + 1) as u64);
    }
}

#[test]
fn terminal_snapshot_uses_loaded_shape_with_known_or_unknown_timing() {
    for nanos in [0, MS / 10] {
        let mut s = engine(2, false);
        let mut graphs = super::tests::duration_graphs(2);
        graphs.retain(|g| g.kind != GraphKind::Snapshot || g.batch_capacity == 2);
        for graph in &mut graphs {
            if graph.kind == GraphKind::Snapshot {
                graph.estimated_duration_ns = nanos;
            }
        }
        s.measured_graph_durations(&graphs).unwrap();
        s.configure_policy(PolicyConfig::throughput()).unwrap();
        let terminal = add(&mut s, 1, 64, 1);
        execute_phase(&mut s, GraphKind::Init, terminal);
        execute_phase(&mut s, GraphKind::Prefill, terminal);
        assert_eq!(s.costs.duration(GraphKind::Snapshot, 1, 1), None);
        assert_eq!(s.costs.duration(GraphKind::Snapshot, 2, 1), Some(nanos));
        let plan = s.plan().unwrap();
        assert_eq!(plan.kind, GraphKind::Snapshot);
        assert_eq!(plan.batch_capacity, 2);
        assert_eq!(plan.lanes.len(), 1);
        assert_eq!(plan.origin, if nanos == 0 { PlanOrigin::Discovery } else { PlanOrigin::Ordinary });
        step(&mut s, 0);
        assert!(s.request(terminal).is_err());
    }
}


fn feedback_window_engine(rows: Option<usize>, policy: PolicyConfig) -> RequestScheduler {
    let mut s = RequestScheduler::new(
        [7; 32],
        SchedulerLimits {
            max_active: 4,
            request_slots: 4,
            max_sequence_tokens: 8192,
            prefill_chunk_size: 512,
            pages: 1024,
            snapshots: 256,
        },
        SchedulerCapabilities {
            completion_token_capacity: 16,
            vocabulary: 1024,
            page_tokens: 64,
            vision: crate::model::VisionCapabilities::disabled(),
            extra_features_per_image: 0,
            draft_pages_per_request: 0,
            completion_inputs: vec![],
            async_grammar_graphs: vec![],
            speculative_allocations: vec![],
            state_rows_per_request: rows,
            core_parameters: vec![],
        },
    )
    .unwrap();
    let mut graphs = super::tests::duration_graphs(4);
    graphs.retain(|g| g.kind != GraphKind::Speculative);
    s.measured_graph_durations(&graphs).unwrap();
    s.configure_policy(policy).unwrap();
    s
}

#[test]
fn feedback_prefill_tails_progress_before_existing_generations_finish() {
    for rows in [None, Some(1), Some(2)] {
        for policy in [PolicyConfig::throughput(), PolicyConfig::default()] {
            let mut s = feedback_window_engine(rows, policy);
            for capacity in [64, 128, 256, 512] {
                set_cost(&mut s, GraphKind::Prefill, 1, capacity, 31 * MS);
            }
            for batch in [1, 2, 4] {
                set_cost(
                    &mut s,
                    GraphKind::Decode,
                    batch,
                    1,
                    (22 + batch as u64 / 2) * MS,
                );
            }
            let handles = (0..4)
                .map(|id| {
                    s.admit(RequestSpec {
                        prompt: vec![id; 87],
                        message_boundaries: vec![42, 82, 87],
                        conditioning: vec![],
                        max_new_tokens: 256,
                        grammar_constrained: false,
                        prompt_logprobs: false,
                        prefill_only: false,
                        growable_output: true,
                        preserve_message_anchor: false,
                        cache_write_policy: Default::default(),
                    })
                    .unwrap()
                })
                .collect::<Vec<_>>();
            let mut running = std::collections::VecDeque::new();
            let mut first_output = [false; 4];
            let started = s.now_ns;
            let mut launches = 0;
            let mut drains = 0;
            let mut draining = false;
            while s.slots.iter().any(|slot| slot.request.is_some()) && launches < 4096 {
                while running.len() < 2 {
                    let Some(plan) = s.plan() else {
                        if !first_output.iter().all(|v| *v)
                            && !draining
                            && !s.submissions.is_empty()
                            && !s.submissions.values().any(|v| v.blocks_following)
                        {
                            drains += 1;
                            draining = true;
                        }
                        break;
                    };
                    draining = false;
                    let fence = Fence(s.submitted.0 + 1);
                    s.commit(&plan, fence).unwrap();
                    running.push_back((plan, fence));
                    launches += 1;
                }
                let (plan, fence) = running
                    .pop_front()
                    .expect("live requests must make progress");
                let finish = s.submissions[&fence].expected_finish_ns.max(s.now_ns);
                s.advance_to(finish).unwrap();
                complete_timed(
                    &mut s,
                    &plan,
                    fence,
                    0,
                    true,
                    gpu_time(plan.estimated_duration_ns()),
                );
                if plan.kind == GraphKind::Prefill {
                    for lane in &plan.lanes {
                        if lane.start_position + lane.tokens as u64 == 87 {
                            let index = handles.iter().position(|h| *h == lane.request).unwrap();
                            first_output[index] = true;
                            // Four three-chunk prompts cost 372ms of prefill.
                            // Allow lifecycle work and drain latency, but never
                            // a generation-sized wait for an eligible tail.
                            assert!(s.now_ns - started <= 1_000 * MS);
                        }
                    }
                }
                if handles
                    .iter()
                    .any(|h| s.request(*h).map_or(true, |r| r.generated_tokens >= 256))
                {
                    assert!(
                        first_output.iter().all(|v| *v),
                        "a feedback-only prompt tail was hidden behind an entire generation"
                    );
                }
            }
            assert!(first_output.iter().all(|v| *v));
            assert!(
                drains <= 4,
                "feedback drain/refill oscillated without serving the prompt tails"
            );
            assert!(!s.slots.iter().any(|slot| slot.request.is_some()));
        }
    }
}

#[test]
fn higher_value_init_chains_behind_disjoint_decode_but_never_crosses_its_barrier() {
    let mut s = feedback_window_engine(None, PolicyConfig::throughput());
    set_cost(&mut s, GraphKind::Decode, 1, 1, 10 * MS);
    let existing = add(&mut s, 1, 64, 128);
    ready(&mut s, &[existing]);
    let plan = s.plan().unwrap();
    assert_eq!(plan.kind, GraphKind::Decode);
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&plan, fence).unwrap();
    for capacity in [64, 128, 256, 512] {
        set_cost(&mut s, GraphKind::Prefill, 1, capacity, MS);
    }
    let waiting = add(&mut s, 2, 54, 128);
    // Disjoint-slot Init chains directly behind in-flight Decode instead of draining, while
    // retaining its trailing feedback barrier so nothing crosses it.
    let feedback = s.plan().unwrap();
    assert_eq!(feedback.kind, GraphKind::Init);
    assert!(feedback.requires_feedback && feedback.lanes.iter().any(|l| l.request == waiting));
    assert!(!s.plan_requires_empty_queue(&feedback));
    let next = Fence(s.submitted.0 + 1);
    s.commit(&feedback, next).unwrap();
    assert!(s.plan().is_none(), "feedback still blocks following work until completion");
    let finish = s.submissions[&fence].expected_finish_ns;
    s.advance_to(finish).unwrap();
    complete_timed(
        &mut s,
        &plan,
        fence,
        0,
        true,
        gpu_time(plan.estimated_duration_ns()),
    );
    assert!(s.plan().is_none(), "in-flight Init still blocks following work after Decode finishes");
}

#[test]
fn grammar_constrained_init_drains_inflight_decode_and_never_crosses_its_barrier() {
    // Grammar-constrained lanes need an exclusive feedback window, so an Init that would
    // otherwise chain on a disjoint slot waits for the queue to drain instead.
    let mut s = feedback_window_engine(None, PolicyConfig::throughput());
    set_cost(&mut s, GraphKind::Decode, 1, 1, 10 * MS);
    let existing = add(&mut s, 1, 64, 128);
    ready(&mut s, &[existing]);
    let plan = s.plan().unwrap();
    assert_eq!(plan.kind, GraphKind::Decode);
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&plan, fence).unwrap();
    for capacity in [64, 128, 256, 512] {
        set_cost(&mut s, GraphKind::Prefill, 1, capacity, MS);
    }
    let waiting = add(&mut s, 2, 54, 128);
    s.request_mut(waiting).unwrap().grammar_constrained = true;
    let init = s.phase_plan(GraphKind::Init, Some(waiting));
    assert!(s.plan_requires_feedback(&init));
    assert!(
        s.plan_requires_empty_queue(&init),
        "grammar-constrained Init must drain the in-flight Decode"
    );
    assert!(
        s.plan().is_none(),
        "refilling decode hides higher-value feedback work"
    );
    let finish = s.submissions[&fence].expected_finish_ns;
    s.advance_to(finish).unwrap();
    complete_timed(
        &mut s,
        &plan,
        fence,
        0,
        true,
        gpu_time(plan.estimated_duration_ns()),
    );
    let feedback = s.plan().unwrap();
    assert_eq!(feedback.kind, GraphKind::Init);
    assert!(feedback.requires_feedback && feedback.lanes.iter().any(|l| l.request == waiting));
    let next = Fence(s.submitted.0 + 1);
    s.commit(&feedback, next).unwrap();
    assert!(s.plan().is_none(), "feedback still owns the entire window");
}

#[test]
fn stale_feedback_winner_drains_once_then_rejoins_the_pipeline() {
    // An already-measured stale ordinary Decode cohort pipelines directly behind an in-flight
    // Decode frame and refreshes asynchronously from CUDA GPU timing (`timing.gpu_ns`) without
    // draining the 2-frame pipeline.
    let mut policy = PolicyConfig::throughput();
    policy.estimate_ttl_ns = 3 * MS;
    let mut s = feedback_window_engine(None, policy);
    let handles = (0..2)
        .map(|id| add(&mut s, id + 1, 64, 128))
        .collect::<Vec<_>>();
    ready(&mut s, &handles);
    for batch in [1, 2] {
        set_cost(&mut s, GraphKind::Decode, batch, 1, 10 * MS);
    }
    set_cost(&mut s, GraphKind::Decode, 4, 1, 100 * MS);
    let first = s.phase_plan(GraphKind::Decode, Some(handles[0]));
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&first, fence).unwrap();
    s.advance_to(s.now_ns + 4 * MS).unwrap();
    set_cost(&mut s, GraphKind::Decode, 1, 1, 10 * MS);
    // Decode(B=2) is stale (TTL expired) but already has a retained measured cost (10 ms),
    // so it wins AND pipelines directly into Frame 1 without draining Frame 0.
    let queued_refresh = s
        .plan()
        .expect("stale already-measured ordinary Decode(B=2) should pipeline asynchronously");
    assert_eq!(queued_refresh.batch_capacity, 2);
    assert!(!s.plan_requires_feedback(&queued_refresh));
    assert!(!s.plan_requires_empty_queue(&queued_refresh));
    let next = Fence(s.submitted.0 + 1);
    s.commit(&queued_refresh, next).unwrap();
    assert_eq!(s.submissions.len(), 2);

    s.advance_to(s.submissions[&fence].expected_finish_ns)
        .unwrap();
    complete_timed(
        &mut s,
        &first,
        fence,
        0,
        true,
        gpu_time(first.estimated_duration_ns()),
    );
    s.advance_to(s.submissions[&next].expected_finish_ns)
        .unwrap();
    let mut queued_timing = gpu_time(queued_refresh.estimated_duration_ns());
    queued_timing.queued = true;
    complete_timed(&mut s, &queued_refresh, next, 0, true, queued_timing);
    assert!(
        s.costs.is_fresh(cost::Key::from_step(&queued_refresh)),
        "queued completion GPU timing must refresh the stale Decode(B=2) estimate"
    );
    for _ in 0..2 {
        let plan = s.plan().expect("refreshed work must stay 2-frame pipelined");
        assert!(!s.plan_requires_feedback(&plan));
        let fence = Fence(s.submitted.0 + 1);
        s.commit(&plan, fence).unwrap();
    }
    assert_eq!(s.submissions.len(), 2);
}

fn terminal_competition(policy: PolicyConfig) -> (RequestScheduler, RequestHandle, RequestHandle) {
    let mut s = engine(2, false);
    s.configure_policy(policy).unwrap();
    let continuing = add(&mut s, 1, 64, 4096);
    let terminal = add(&mut s, 2, 64, 1);
    for kind in [GraphKind::Init, GraphKind::Prefill, GraphKind::Snapshot] {
        execute_phase(&mut s, kind, continuing);
    }
    for kind in [GraphKind::Init, GraphKind::Prefill] {
        execute_phase(&mut s, kind, terminal);
    }
    for batch in [1, 2] {
        set_cost(&mut s, GraphKind::Snapshot, batch, 1, 10 * MS);
    }
    (s, terminal, continuing)
}

#[test]
fn terminal_value_competes_with_decode_without_an_unconditional_priority() {
    for (value, expected) in [(1.0, GraphKind::Decode), (1024.0, GraphKind::Snapshot)] {
        let (mut s, terminal, _) = terminal_competition(PolicyConfig {
            token_fairness: 0.0, terminal_value: value, terminal_age_price: 0.0,
            ..PolicyConfig::throughput()
        });
        assert_eq!(s.plan().unwrap().kind, expected);
        let since = s.request(terminal).unwrap().accounting.terminal_since_ns.unwrap();
        s.advance_to(since + 1000 * MS).unwrap();
        assert_eq!(s.plan().unwrap().kind, expected);
    }
}

#[test]
fn terminal_age_changes_the_winner_independently_of_streaming_delivery() {
    let (mut s, terminal, _) = terminal_competition(PolicyConfig {
        token_fairness: 0.0, terminal_value: 1.0, terminal_age_price: 1.0,
        ..PolicyConfig::throughput()
    });
    assert_eq!(s.plan().unwrap().kind, GraphKind::Decode);
    let since = s.request(terminal).unwrap().accounting.terminal_since_ns.unwrap();
    s.advance_to(since + 30 * MS).unwrap();
    s.published_output(terminal, s.completed).unwrap();
    let (values, _, scale) = s.lane_values(0);
    let value = values[terminal.slot as usize];
    assert_eq!(value.age_ms, 30.0);
    assert_eq!(value.delivery, 0.0);
    assert!((value.terminal * scale.exp() - 1.0).abs() < 1e-12);
    assert_eq!(s.plan().unwrap().kind, GraphKind::Snapshot);
}

#[test]
fn terminal_age_starts_at_eos_and_survives_an_already_queued_decode() {
    let mut s = engine(1, false);
    let handle = add(&mut s, 1, 64, 128);
    for kind in [GraphKind::Init, GraphKind::Prefill, GraphKind::Snapshot] {
        execute_phase(&mut s, kind, handle);
    }
    let a = s.phase_plan(GraphKind::Decode, Some(handle));
    let first = Fence(s.submitted.0 + 1);
    s.commit(&a, first).unwrap();
    let b = s.phase_plan(GraphKind::Decode, Some(handle));
    let second = Fence(first.0 + 1);
    s.commit(&b, second).unwrap();
    s.advance_to(s.now_ns + MS).unwrap();
    let mut records = completion_records(&s, &a, first, 0);
    records[handle.slot as usize].status = 2;
    s.complete(first, &records, gpu_time(MS)).unwrap();
    let since = s.now_ns;
    assert_eq!(s.request(handle).unwrap().accounting.terminal_since_ns, Some(since));
    assert!(s.plan().is_none());
    s.advance_to(s.now_ns + 5 * MS).unwrap();
    records[handle.slot as usize].submission_sequence = second.0 as i64;
    s.complete(second, &records, gpu_time(MS)).unwrap();
    assert_eq!(s.request(handle).unwrap().accounting.terminal_since_ns, Some(since));
    assert_eq!(s.lane_values(0).0[handle.slot as usize].age_ms, 5.0);
    assert_eq!(s.plan().unwrap().kind, GraphKind::Snapshot);
}

#[test]
fn retiring_boundary_capture_stamps_terminal_start_and_resuming_capture_leaves_it_unset() {
    // Only capacity 512 splits into non-terminal Prefill / TerminalPrefill (window = 256).
    let mut s = engine_with_terminal_prefill(&[512]);
    // Start with an expensive Snapshot estimate so chunk 0 skips the optional message cut at 768
    // and selects non-terminal Prefill(512), setting deferred_prefill.
    set_cost(&mut s, GraphKind::Snapshot, 1, 1, 10 * MS);

    let handle = s
        .admit(RequestSpec {
            prompt: vec![1; 1024],
            message_boundaries: vec![768, 1024],
            conditioning: vec![],
            max_new_tokens: 1,
            grammar_constrained: false,
            prompt_logprobs: false,
            prefill_only: false,
            growable_output: false,
            preserve_message_anchor: false,
            cache_write_policy: Default::default(),
        })
        .unwrap();
    initialize(&mut s, handle);

    let first = s.plan().unwrap();
    assert_eq!(
        (first.kind, first.token_capacity, first.lanes[0].tokens),
        (GraphKind::Prefill, 512, 512)
    );
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&first, fence).unwrap();
    complete(&mut s, &first, fence, 0, false);
    assert!(s.request(handle).unwrap().deferred_prefill);

    // Once Snapshot timing drops within the checkpoint budget, chunk 1 cuts at message boundary
    // 768 (256 tokens). Because deferred_prefill is set, it must run TerminalPrefill(512) to
    // rebuild complete continuation state before capturing the message checkpoint.
    set_cost(&mut s, GraphKind::Snapshot, 1, 1, MS / 10);

    let second = s.plan().unwrap();
    assert_eq!(
        (second.kind, second.token_capacity, second.lanes[0].tokens),
        (GraphKind::TerminalPrefill, 512, 256)
    );
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&second, fence).unwrap();
    complete(&mut s, &second, fence, 0, false);
    // Mid-request message boundary capture resumes Prefill and must not stamp terminal_since_ns.
    let request = s.request(handle).unwrap();
    assert!(!request.deferred_prefill);
    assert_eq!(request.phase, RequestPhase::Snapshot);
    assert_eq!(request.boundary_capture.unwrap().resume, RequestPhase::Prefill);
    assert_eq!(request.accounting.terminal_since_ns, None);

    let msg_snap = s.plan().unwrap();
    assert_eq!(msg_snap.kind, GraphKind::Snapshot);
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&msg_snap, fence).unwrap();
    complete(&mut s, &msg_snap, fence, 0, false);
    assert!(!s.request(handle).unwrap().deferred_prefill);

    // Final prefill finishes max_new_tokens=1 with deferred_prefill cleared, so the armed prompt
    // capture transitions into a retiring Snapshot capture and stamps terminal_since_ns.
    let third = s.plan().unwrap();
    assert_eq!(
        (third.kind, third.token_capacity, third.lanes[0].tokens),
        (GraphKind::Prefill, 256, 256)
    );
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&third, fence).unwrap();
    s.advance_to(s.now_ns + 5 * MS).unwrap();
    complete(&mut s, &third, fence, 0, false);

    let since = s.now_ns;
    let request = s.request(handle).unwrap();
    assert_eq!(request.phase, RequestPhase::Snapshot);
    assert_eq!(
        request.boundary_capture.unwrap().resume,
        RequestPhase::Snapshot
    );

    s.advance_to(since + 5 * MS).unwrap();
    assert_eq!(s.lane_values(0).0[handle.slot as usize].age_ms, 5.0);
    assert_eq!(
        s.request(handle).unwrap().accounting.terminal_since_ns,
        Some(since)
    );
    let snap = s.plan().unwrap();
    assert_eq!(snap.kind, GraphKind::Snapshot);
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&snap, fence).unwrap();
    let records = completion_records(&s, &snap, fence, 0);
    s.complete(fence, &records, Default::default()).unwrap();
    assert_eq!(s.request(handle).unwrap().phase, RequestPhase::Finishing);
    assert!(s.finish(handle).unwrap().is_some());

    // A prompt boundary capture that resumes Decode must also leave terminal_since_ns unset.
    let continuing = add(&mut s, 2, 256, 8);
    initialize(&mut s, continuing);
    let prefill = s.plan().unwrap();
    assert_eq!(prefill.kind, GraphKind::Prefill);
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&prefill, fence).unwrap();
    complete(&mut s, &prefill, fence, 0, false);
    let request = s.request(continuing).unwrap();
    assert_eq!(request.phase, RequestPhase::Snapshot);
    assert_eq!(request.boundary_capture.unwrap().resume, RequestPhase::Decode);
    assert_eq!(request.accounting.terminal_since_ns, None);
    assert_eq!(s.plan().unwrap().kind, GraphKind::Snapshot);
}

#[test]
fn terminal_cohort_matches_exhaustive_common_utility_scoring() {
    let mut s = engine(4, false);
    s.configure_policy(PolicyConfig::throughput()).unwrap();
    let handles: Vec<_> = (1..=4).map(|id| add(&mut s, id, 64, 1)).collect();
    for &handle in handles.iter().rev() {
        execute_phase(&mut s, GraphKind::Init, handle);
        execute_phase(&mut s, GraphKind::Prefill, handle);
    }
    for (batch, duration) in [(1, 4 * MS), (2, 5 * MS), (4, 30 * MS)] {
        set_cost(&mut s, GraphKind::Snapshot, batch, 1, duration);
    }
    let (values, age, _) = s.lane_values(0);
    let mut best = f64::NEG_INFINITY;
    for mask in 1u64..16 {
        let batch = (mask.count_ones() as usize).next_power_of_two();
        let ns = s.costs.duration(GraphKind::Snapshot, batch, 1).unwrap();
        let ms = ns as f64 / 1e6;
        let work = policy::bits(mask).map(|slot| values[slot].finish(ms, ms)).sum();
        best = best.max(ValueRate::new(ns, work, age).score);
    }
    let plan = s.plan().unwrap();
    assert!((plan.selection_value_rate() - best).abs() < 1e-12);
    assert_eq!(plan.batch_capacity, 2);
    assert!(!plan.lanes.iter().any(|lane| lane.request == handles[0]));
}

#[test]
fn speculative_lookahead_reuses_request_and_reconciles_variable_acceptance() {
    let mut scheduler = engine(1, true);
    let handle = add(&mut scheduler, 5, 64, 32);
    ready(&mut scheduler, &[handle]);
    for width in [1, 2, 4, 8] { set_cost(&mut scheduler, GraphKind::Speculative, 1, width, MS); }
    let first = scheduler.plan().unwrap();
    assert_eq!(first.kind, GraphKind::Speculative);
    assert!(first.token_capacity > 1);
    let first_fence = Fence(scheduler.submitted.0 + 1);
    scheduler.commit(&first, first_fence).unwrap();
    let second = scheduler.plan().unwrap();
    assert_eq!(second.lanes[0].request, handle);
    assert_eq!(second.lanes[0].start_position, first.lanes[0].start_position + first.lanes[0].tokens as u64);
    let second_fence = Fence(scheduler.submitted.0 + 1);
    scheduler.commit(&second, second_fence).unwrap();
    assert!(scheduler.plan().is_none());
    let records = completion_records(&scheduler, &first, first_fence, 0);
    scheduler.complete(first_fence, &records, gpu_time(MS)).unwrap();
    assert_eq!(scheduler.request(handle).unwrap().scheduled_consumed,
        scheduler.request(handle).unwrap().consumed_tokens + second.lanes[0].tokens as u64);
    let records = completion_records(&scheduler, &second, second_fence, 0);
    scheduler.complete(second_fence, &records, gpu_time(MS)).unwrap();
    let request = scheduler.request(handle).unwrap();
    assert_eq!(request.pending, 0);
    assert_eq!(request.scheduled_consumed, request.consumed_tokens);
}

#[test]
fn speculative_lookahead_bounds_output_by_all_pending_lane_ceilings() {
    let mut scheduler = engine(1, true);
    let handle = add(&mut scheduler, 5, 64, 10);
    ready(&mut scheduler, &[handle]);
    for width in [1, 2, 4, 8] { set_cost(&mut scheduler, GraphKind::Speculative, 1, width, MS); }
    let before = scheduler.request(handle).unwrap().generated_tokens as usize;
    let first = scheduler.plan().unwrap();
    let fence = Fence(scheduler.submitted.0 + 1);
    scheduler.commit(&first, fence).unwrap();
    let second = scheduler.plan().unwrap();
    assert!(before + first.lanes[0].tokens + second.lanes[0].tokens <= 10);
}

#[test]
fn projected_speculative_service_does_not_commit_output_or_publication() {
    let mut scheduler = engine(1, true);
    let handle = add(&mut scheduler, 5, 64, 32);
    ready(&mut scheduler, &[handle]);
    for width in [1, 2, 4, 8] { set_cost(&mut scheduler, GraphKind::Speculative, 1, width, MS); }
    let plan = scheduler.plan().unwrap();
    let before = scheduler.request(handle).unwrap().accounting;
    let fence = Fence(scheduler.submitted.0 + 1);
    scheduler.commit(&plan, fence).unwrap();
    let request = scheduler.request(handle).unwrap();
    let projected = scheduler.projected_service(request);
    assert!(projected.tokens.is_some());
    let mut unserved = request.accounting.service.tokens.unwrap();
    unserved.observe(plan.estimated_duration_ns() as f64 / 1e6, 0.0,
        scheduler.service_rates(request).0.unwrap(), scheduler.policy.adaptation_ms);
    assert!(projected.tokens.unwrap().log_price(1.0) < unserved.log_price(1.0));
    assert_eq!(request.accounting.committed_output_tokens, before.committed_output_tokens);
    assert_eq!(request.accounting.published_deliveries, before.published_deliveries);
    assert!(scheduler.submissions[&fence].as_text().unwrap().expected_tokens[handle.slot as usize] > 1.0);
}

#[test]
fn projected_delivery_age_uses_the_expected_delivery_endpoint() {
    let mut scheduler = engine(2, false);
    let handles = [add(&mut scheduler, 1, 64, 32), add(&mut scheduler, 2, 64, 32)];
    ready(&mut scheduler, &handles);
    let first = scheduler.plan().unwrap();
    let fence = Fence(scheduler.submitted.0 + 1);
    scheduler.commit(&first, fence).unwrap();
    let finish = scheduler.submissions[&fence].expected_finish_ns;
    let (values, _, _) = scheduler.lane_values(finish - scheduler.now_ns + 3 * MS);
    assert_eq!(values[handles[0].slot as usize].age_ms, 3.0);
}

#[test]
fn host_prefix_allocator_honors_budget_and_gpu_allocator_preserves_lane_ceilings() {
    let mut scheduler = engine(2, true);
    let handles = [add(&mut scheduler, 1, 64, 32), add(&mut scheduler, 2, 64, 32)];
    ready(&mut scheduler, &handles);
    let mask = handles.iter().fold(0, |mask, handle| mask | 1 << handle.slot);
    let exact = scheduler.round_lengths(mask, 2, 7, 8, 5);
    assert_eq!(exact.iter().sum::<usize>(), 5);
    assert!(handles.iter().all(|handle| exact[handle.slot as usize] >= 1));
    scheduler.capabilities.speculative_allocations.push((2, 7, 8, 5, crate::execution::PrefixAllocation::Gpu));
    let ceilings = scheduler.round_lengths(mask, 2, 7, 8, 5);
    assert_eq!(ceilings[handles[0].slot as usize], 8);
    assert_eq!(ceilings[handles[1].slot as usize], 8);
}

#[test]
fn acceptance_probe_charges_one_round_preserves_timing_credit_and_carries_debt() {
    let mut state = refresh::RefreshState::default();
    state.complete(PlanOrigin::Ordinary, gpu_time(495 * MS));
    assert!(state.acceptance_ready());
    let timing_credit = state.credit_ns;
    let round = ScheduledStep { draft_tokens: 7, kind: GraphKind::Speculative,
        batch_capacity: 1, token_capacity: 8, packed_token_capacity: 8,
        mixed: None, requires_feedback: true,
        lanes: vec![ScheduledLane { request: RequestHandle { slot: 0, generation: 1 }, start_position: 65, tokens: 8 }] };
    state.validate(PlanOrigin::AcceptanceStart(0)).unwrap();
    state.commit(PlanOrigin::AcceptanceStart(0), Fence(7), &round);
    assert!(!state.acceptance_ready());
    assert!(state.validate_completion(PlanOrigin::AcceptanceStart(0),
        ExecutionTiming { queued: true, ..gpu_time(10 * MS) }).is_err());
    state.complete(PlanOrigin::AcceptanceStart(0), gpu_time(10 * MS));
    assert_eq!(state.acceptance_credit_ns, -5.0 * MS as f64);
    assert_eq!(state.credit_ns, timing_credit);
    assert!(!state.active());
    state.abort();
    assert_eq!(state.acceptance_credit_ns, -5.0 * MS as f64);
    assert_eq!(state.credit_ns, 0.0);
}

#[test]
fn incremental_acceptance_probe_charge_avoids_long_lockout_on_slow_rounds() {
    let mut state = refresh::RefreshState::default();
    state.complete(PlanOrigin::Ordinary, gpu_time(495 * MS));
    assert!(state.acceptance_ready());
    let round = ScheduledStep { draft_tokens: 7, kind: GraphKind::Speculative,
        batch_capacity: 1, token_capacity: 8, packed_token_capacity: 8,
        mixed: None, requires_feedback: true,
        lanes: vec![ScheduledLane { request: RequestHandle { slot: 0, generation: 1 }, start_position: 65, tokens: 8 }] };
    // Probing w=8 (117 ms) over w=4 (72 ms) charges only the 45 ms incremental overhead, not 117 ms.
    let origin = PlanOrigin::AcceptanceStart(72 * MS);
    state.validate(origin).unwrap();
    state.commit(origin, Fence(1), &round);
    state.complete(origin, gpu_time(117 * MS));
    assert_eq!(state.acceptance_credit_ns, -40.0 * MS as f64);
    // Refilling 45 ms takes 4,455 ms of ordinary time (not 11,583 ms).
    state.complete(PlanOrigin::Ordinary, gpu_time(4455 * MS));
    assert!(state.acceptance_ready());
    // A noisy/overestimated baseline still charges the 5 ms floor so probes cannot spin.
    let noisy = PlanOrigin::AcceptanceStart(80 * MS);
    state.commit(noisy, Fence(2), &round);
    state.complete(noisy, gpu_time(70 * MS));
    assert_eq!(state.acceptance_credit_ns, 0.0);
    assert!(!state.acceptance_ready());
}

#[test]
fn conditional_acceptance_and_fast_population_warmup_avoid_shallow_width_trap() {
    // Warm the population with 8 w=4 rounds at ~0.78 per-step conditional survival.
    let mut warm = engine(1, true);
    warm.enable_speculation(&[1, 2, 4, 8]).unwrap();
    warm.fixed_speculative_width(Some(4)).unwrap();
    for (w, ms) in [(1, 38), (2, 52), (4, 73), (8, 109)] {
        set_cost(&mut warm, GraphKind::Speculative, 1, w, ms * MS);
    }
    let warmup = add(&mut warm, 1, 64, 4096);
    ready(&mut warm, &[warmup]);
    let mut row = [-1.0f32; 15];
    row[..3].copy_from_slice(&[0.78, 0.78f32.powi(2), 0.78f32.powi(3)]);
    for _ in 0..8 {
        host_round(&mut warm, 2, Some((warmup, &row)));
    }
    let learned_population = warm.forecasts.population.clone();

    // Steep round-latency curve matching Orin Nano (w=1: 38ms, w=2: 52ms, w=4: 73ms, w=8: 109ms).
    let mut s = engine(1, true);
    s.enable_speculation(&[1, 2, 4, 8]).unwrap();
    s.forecasts.population = learned_population;
    for (w, ms) in [(1, 38), (2, 52), (4, 73), (8, 109)] {
        set_cost(&mut s, GraphKind::Speculative, 1, w, ms * MS);
    }

    // A newly admitted request immediately selects w=4 without getting trapped in w=2.
    let req = add(&mut s, 2, 64, 4096);
    ready(&mut s, &[req]);
    assert_eq!(s.plan().unwrap().token_capacity, 4);

    // Even if a request runs shallow w=2 rounds with high depth-0 acceptance (0.85),
    // conditional survival keeps S_1, S_2 proportional so w=4 continues to win.
    for _ in 0..10 {
        s.request_mut(req).unwrap().acceptance.observe(10, 1, 1, true, Some(&[0.85f32; 15]));
    }
    assert_eq!(s.plan().unwrap().token_capacity, 4);

    // Population remains monotonically non-increasing after shallow w=2 updates.
    for _ in 0..20 {
        s.forecasts.observe_population_row(&[(0, 0.90)]);
    }
    assert!(s.forecasts.population.windows(2).all(|p| p[0] >= p[1]), "{:?}", s.forecasts.population);
}

fn joined_round_engine(allocation: crate::execution::PrefixAllocation) -> RequestScheduler {
    let mut scheduler = engine(2, true);
    let mut graphs = super::tests::duration_graphs(2);
    graphs.iter_mut().for_each(|graph| graph.estimated_duration_ns = 10 * MS);
    let graph = crate::execution::GraphDescriptor { grammar_delivery: false, output_bindings: vec![], tuned_bindings: vec![],
        confidence_width: if allocation == crate::execution::PrefixAllocation::Gpu { 7 } else { 0 },
        name: "speculative-b2-d7-w8-p5".into(),
        kind: GraphKind::Speculative, sampling_mode: SamplingMode::General,
        draft_tokens: 7, handle: 1, batch_capacity: 2, token_capacity: 8,
        packed_token_capacity: 5, prefill_capacity: 0, estimated_duration_ns: MS, input_bindings: vec![] };
    graphs.push(graph);
    scheduler.measured_graph_durations(&graphs).unwrap();
    scheduler.capabilities.speculative_allocations = vec![(2, 7, 8, 5, allocation)];
    scheduler
}

#[test]
fn device_prefix_completion_validates_aggregate_budget_atomically() {
    let mut scheduler = joined_round_engine(crate::execution::PrefixAllocation::Gpu);
    let handles = [add(&mut scheduler, 1, 64, 32), add(&mut scheduler, 2, 64, 32)];
    ready(&mut scheduler, &handles);
    let plan = scheduler.plan().unwrap();
    assert_eq!(plan.packed_token_capacity, 5);
    assert!(plan.lanes.iter().all(|lane| lane.tokens == 8));
    let fence = Fence(scheduler.submitted.0 + 1);
    scheduler.commit(&plan, fence).unwrap();
    let mut records = completion_records(&scheduler, &plan, fence, 0);
    for handle in handles { records[handle.slot as usize].vector.as_mut().unwrap().offered_drafts = 2; }
    let before = scheduler.request(handles[0]).unwrap().generated_tokens;
    assert!(scheduler.complete_packed_round(fence, &records, gpu_time(MS), &vec![vec![0.5; 15]; 2]).is_err());
    assert_eq!(scheduler.request(handles[0]).unwrap().generated_tokens, before);
    assert!(scheduler.submissions.contains_key(&fence));
    records[handles[1].slot as usize].vector.as_mut().unwrap().offered_drafts = 1;
    let output = scheduler.complete_packed_round(fence, &records, gpu_time(MS), &vec![vec![0.5; 15]; 2]).unwrap();
    assert_eq!(output.len(), 2);
}

#[test]
fn host_prefix_completion_uses_exact_lengths_without_confidence_sidecar() {
    let mut scheduler = joined_round_engine(crate::execution::PrefixAllocation::Host);
    let handles = [add(&mut scheduler, 1, 64, 32), add(&mut scheduler, 2, 64, 32)];
    ready(&mut scheduler, &handles);
    let plan = scheduler.plan().unwrap();
    assert_eq!(plan.packed_token_capacity, 5);
    assert_eq!(plan.lanes.iter().map(|lane| lane.tokens).sum::<usize>(), 5);
    let fence = Fence(scheduler.submitted.0 + 1);
    scheduler.commit(&plan, fence).unwrap();
    let mut records = completion_records(&scheduler, &plan, fence, 0);
    for lane in &plan.lanes { records[lane.request.slot as usize].vector.as_mut().unwrap().offered_drafts = lane.tokens as i64 - 1; }
    let output = scheduler.complete(fence, &records, gpu_time(MS)).unwrap();
    assert_eq!(output.len(), 2);
}

#[test]
fn queued_completion_progress_is_bounded_by_lane_extent_not_reservation_cursor() {
    let mut scheduler = engine(1, true);
    let handle = add(&mut scheduler, 5, 64, 32);
    ready(&mut scheduler, &[handle]);
    for width in [1, 2, 4, 8] { set_cost(&mut scheduler, GraphKind::Speculative, 1, width, MS); }
    let first = scheduler.plan().unwrap();
    let first_fence = Fence(scheduler.submitted.0 + 1);
    scheduler.commit(&first, first_fence).unwrap();
    let mut second = scheduler.plan().unwrap();
    second.step.lanes[0].tokens = 1;
    let second_fence = Fence(scheduler.submitted.0 + 1);
    scheduler.commit(&second, second_fence).unwrap();
    let records = completion_records(&scheduler, &first, first_fence, 0);
    scheduler.complete(first_fence, &records, gpu_time(MS)).unwrap();
    let mut records = completion_records(&scheduler, &second, second_fence, 0);
    let record = &mut records[handle.slot as usize];
    record.consumed_tokens += 1;
    record.generated_tokens += 1;
    let vector = record.vector.as_mut().unwrap();
    vector.emitted_count = 2;
    vector.accepted_drafts = 1;
    vector.tokens[1] = 99;
    let before = scheduler.request(handle).unwrap().generated_tokens;
    assert!(scheduler.complete(second_fence, &records, gpu_time(MS)).is_err());
    assert_eq!(scheduler.request(handle).unwrap().generated_tokens, before);
}

#[test]
fn pending_advance_ceilings_follow_queued_rounds_and_retirement() {
    let mut scheduler = engine(1, true);
    let handle = add(&mut scheduler, 5, 64, 32);
    ready(&mut scheduler, &[handle]);
    for width in [1, 2, 4, 8] { set_cost(&mut scheduler, GraphKind::Speculative, 1, width, MS); }
    assert_eq!(scheduler.pending_token_ceiling(handle), 0);
    let first = scheduler.plan().unwrap();
    let first_fence = Fence(scheduler.submitted.0 + 1);
    scheduler.commit(&first, first_fence).unwrap();
    let second = scheduler.plan().unwrap();
    let second_fence = Fence(scheduler.submitted.0 + 1);
    scheduler.commit(&second, second_fence).unwrap();
    let ceilings = [first.lanes[0].tokens, second.lanes[0].tokens];
    assert_eq!(scheduler.pending_token_ceiling(handle), ceilings[0] + ceilings[1]);
    assert_eq!(scheduler.pending_ceiling(scheduler.request(handle).unwrap()), ceilings[0] + ceilings[1]);
    let records = completion_records(&scheduler, &first, first_fence, 0);
    scheduler.complete(first_fence, &records, gpu_time(MS)).unwrap();
    assert_eq!(scheduler.pending_token_ceiling(handle), ceilings[1]);
    assert_eq!(scheduler.pending_ceiling(scheduler.request(handle).unwrap()), ceilings[1]);
    let records = completion_records(&scheduler, &second, second_fence, 0);
    scheduler.cancel(handle).unwrap();
    // A retired handle still reports the lanes its queued round retains.
    assert_eq!(scheduler.pending_token_ceiling(handle), ceilings[1]);
    scheduler.complete(second_fence, &records, gpu_time(MS)).unwrap();
    assert_eq!(scheduler.pending_token_ceiling(handle), 0);
}

#[test]
fn queued_generation_acknowledges_a_finished_predecessor_without_more_output() {
    let mut scheduler = engine(1, true);
    let handle = add(&mut scheduler, 5, 64, 32);
    ready(&mut scheduler, &[handle]);
    for width in [1, 2, 4, 8] { set_cost(&mut scheduler, GraphKind::Speculative, 1, width, MS); }
    let first = scheduler.plan().unwrap();
    let first_fence = Fence(scheduler.submitted.0 + 1);
    scheduler.commit(&first, first_fence).unwrap();
    let second = scheduler.plan().unwrap();
    let second_fence = Fence(scheduler.submitted.0 + 1);
    scheduler.commit(&second, second_fence).unwrap();
    let mut records = completion_records(&scheduler, &first, first_fence, 0);
    records[handle.slot as usize].status = 2;
    let output = scheduler.complete(first_fence, &records, gpu_time(MS)).unwrap();
    assert_eq!(output.len(), 1);
    assert!(scheduler.plan().is_none());
    let request = scheduler.request(handle).unwrap();
    let mut records = vec![CompletionRecord::default(); scheduler.limits.request_capacity()];
    records[handle.slot as usize] = CompletionRecord {
        generation: handle.generation as i64, submission_sequence: second_fence.0 as i64,
        consumed_tokens: request.consumed_tokens as i64, generated_tokens: request.generated_tokens as i64,
        token_id: -1, status: 2,
        vector: Some(TokenVector { verification_width: second.token_capacity as i64,
            draft_cache_consumed: -1, ..Default::default() }), ..Default::default()
    };
    let committed = request.accounting.committed_output_tokens;
    assert!(scheduler.complete(second_fence, &records, gpu_time(MS)).unwrap().is_empty());
    let request = scheduler.request(handle).unwrap();
    assert_eq!(request.pending, 0);
    assert_eq!(request.accounting.committed_output_tokens, committed);
    assert_eq!(scheduler.plan().unwrap().kind, GraphKind::Snapshot);
}

#[test]
fn funded_acceptance_probe_compares_offered_prefixes_across_equal_width_budgets() {
    let mut scheduler = engine(2, true);
    scheduler.configure_policy(PolicyConfig::throughput()).unwrap();
    scheduler.enable_speculation(&[1, 8]).unwrap();
    let mut graphs = super::tests::duration_graphs(2);
    graphs.iter_mut().for_each(|graph| graph.estimated_duration_ns = 10 * MS);
    for (packed, duration) in [(4, MS), (7, 13 * MS / 10)] {
        graphs.push(crate::execution::GraphDescriptor { grammar_delivery: false, output_bindings: vec![], tuned_bindings: vec![], confidence_width: 0,
            name: format!("speculative-b2-d7-w8-p{packed}"), kind: GraphKind::Speculative,
            sampling_mode: SamplingMode::General, draft_tokens: 7, handle: 1,
            batch_capacity: 2, token_capacity: 8, packed_token_capacity: packed,
            prefill_capacity: 0, estimated_duration_ns: duration, input_bindings: vec![] });
    }
    scheduler.measured_graph_durations(&graphs).unwrap();
    let handles = [add(&mut scheduler, 1, 64, 32), add(&mut scheduler, 2, 64, 32)];
    ready(&mut scheduler, &handles);
    scheduler.refresh.acceptance_credit_ns = 0.0;
    scheduler.refresh.credit_ns = 0.0;
    let ordinary = scheduler.plan().unwrap();
    assert_eq!((ordinary.token_capacity, ordinary.packed_token_capacity), (8, 4), "origin {:?}, duration {}", ordinary.origin, ordinary.estimated_duration_ns());
    let fence = Fence(scheduler.submitted.0 + 1);
    scheduler.commit(&ordinary, fence).unwrap();
    scheduler.refresh.acceptance_credit_ns = refresh::CREDIT_CAP_NS;
    // Speculative AcceptanceStart stays 2-frame pipelined behind `ordinary`
    // because CUDA event `timing.gpu_ns` isolates GPU duration per frame.
    let probe = scheduler.plan().unwrap();
    assert_eq!(probe.origin, PlanOrigin::AcceptanceStart(MS));
    assert_eq!((probe.token_capacity, probe.packed_token_capacity), (8, 7));
    assert_eq!(probe.lanes.iter().map(|lane| lane.tokens).sum::<usize>(), 7);
    let probe_fence = Fence(fence.0 + 1);
    scheduler.commit(&probe, probe_fence).unwrap();
    let mut records = completion_records(&scheduler, &ordinary, fence, 0);
    for lane in &ordinary.lanes {
        records[lane.request.slot as usize].vector.as_mut().unwrap().offered_drafts = lane.tokens as i64 - 1;
    }
    scheduler.complete(fence, &records, gpu_time(MS)).unwrap();
    let mut probe_records = completion_records(&scheduler, &probe, probe_fence, 0);
    for lane in &probe.lanes {
        probe_records[lane.request.slot as usize].vector.as_mut().unwrap().offered_drafts =
            lane.tokens as i64 - 1;
    }
    scheduler
        .complete(probe_fence, &probe_records, ExecutionTiming { queued: true, ..gpu_time(MS) })
        .unwrap();
}

#[test]
fn funded_refresh_winner_drains_a_busy_generation_queue() {
    let mut scheduler = engine(1, true);
    let handle = add(&mut scheduler, 5, 64, 32);
    ready(&mut scheduler, &[handle]);
    for width in [2, 4, 8] { set_cost(&mut scheduler, GraphKind::Speculative, 1, width, 100 * MS); }
    scheduler.advance_to(scheduler.now_ns + scheduler.policy.estimate_ttl_ns).unwrap();
    set_cost(&mut scheduler, GraphKind::Speculative, 1, 1, MS);
    scheduler.refresh.credit_ns = 0.0;
    scheduler.refresh.acceptance_credit_ns = 0.0;
    let ordinary = scheduler.plan().unwrap();
    assert_eq!(ordinary.token_capacity, 1);
    let fence = Fence(scheduler.submitted.0 + 1);
    scheduler.commit(&ordinary, fence).unwrap();
    scheduler.refresh.credit_ns = refresh::CREDIT_CAP_NS;
    // Speculative RefreshStart stays 2-frame pipelined behind `ordinary`.
    let refresh = scheduler.plan().unwrap();
    assert!(matches!(refresh.origin, PlanOrigin::RefreshStart(_)));
    assert!(refresh.token_capacity > 1);
    let refresh_fence = Fence(fence.0 + 1);
    scheduler.commit(&refresh, refresh_fence).unwrap();
    let records = completion_records(&scheduler, &ordinary, fence, 0);
    scheduler.complete(fence, &records, gpu_time(MS)).unwrap();
    let refresh_records = completion_records(&scheduler, &refresh, refresh_fence, 0);
    scheduler
        .complete(refresh_fence, &refresh_records, ExecutionTiming { queued: true, ..gpu_time(MS) })
        .unwrap();
}

#[test]
fn finished_queued_round_does_not_observe_uncomputed_confidence() {
    let mut scheduler = joined_round_engine(crate::execution::PrefixAllocation::Gpu);
    let handle = add(&mut scheduler, 1, 64, 32);
    ready(&mut scheduler, &[handle]);
    let first = scheduler.plan().unwrap();
    assert_eq!(first.packed_token_capacity, 5);
    let first_fence = Fence(scheduler.submitted.0 + 1);
    scheduler.commit(&first, first_fence).unwrap();
    let second = scheduler.plan().unwrap();
    let second_fence = Fence(scheduler.submitted.0 + 1);
    scheduler.commit(&second, second_fence).unwrap();
    let mut records = completion_records(&scheduler, &first, first_fence, 0);
    records[handle.slot as usize].status = 2;
    records[handle.slot as usize].vector.as_mut().unwrap().offered_drafts = 4;
    scheduler.complete_packed_round(first_fence, &records, gpu_time(MS), &vec![vec![0.9; 15]; 2]).unwrap();
    let population = scheduler.forecasts.population.clone();
    let request = scheduler.request(handle).unwrap();
    let mut records = vec![CompletionRecord::default(); scheduler.limits.request_capacity()];
    records[handle.slot as usize] = CompletionRecord {
        generation: handle.generation as i64, submission_sequence: second_fence.0 as i64,
        consumed_tokens: request.consumed_tokens as i64, generated_tokens: request.generated_tokens as i64,
        token_id: -1, status: 2,
        vector: Some(TokenVector { verification_width: second.token_capacity as i64,
            draft_cache_consumed: -1, ..Default::default() }), ..Default::default()
    };
    scheduler.complete_packed_round(second_fence, &records, gpu_time(MS), &vec![vec![0.0; 15]; 2]).unwrap();
    assert_eq!(scheduler.forecasts.population, population);
    assert_eq!(scheduler.request(handle).unwrap().pending, 0);
}

#[test]
fn host_prefix_allocator_prices_the_configured_acceptance_transform() {
    let mut scheduler = engine(2, true);
    scheduler.configure_policy(PolicyConfig { adaptive_verification_alpha: 0.5, ..PolicyConfig::default() }).unwrap();
    let handles = [add(&mut scheduler, 1, 64, 32), add(&mut scheduler, 2, 64, 32)];
    ready(&mut scheduler, &handles);
    for (index, handle) in handles.into_iter().enumerate() {
        let profile = &mut scheduler.request_mut(handle).unwrap().acceptance;
        *profile = Default::default();
        for _ in 0..8 {
            if index == 0 { profile.observe(0, 1, 1, false, None); }
            else { profile.observe(0, 1, 0, true, Some(&[0.3; 15])); }
        }
    }
    let mask = handles.iter().fold(0, |mask, handle| mask | 1 << handle.slot);
    let mut values = [utility::LaneValue { output_token: 1.0, ..Default::default() }; REQUEST_LANES];
    values[handles[1].slot as usize].output_token = 2.0;
    let lengths = scheduler.prefix_lengths_with_values(mask, 2, 1, 2, 3, false, &values, false);
    assert_eq!(lengths[handles[0].slot as usize], 1);
    assert_eq!(lengths[handles[1].slot as usize], 2);
}

#[test]
fn terminal_decode_records_preserve_the_consumed_output_delta() {
    for (consumed, emitted) in [(0, 1), (1, 0)] {
        let mut scheduler = engine(1, false);
        let handle = add(&mut scheduler, 1, 64, 32);
        ready(&mut scheduler, &[handle]);
        let plan = scheduler.plan().unwrap();
        let fence = Fence(scheduler.submitted.0 + 1);
        scheduler.commit(&plan, fence).unwrap();
        let request = scheduler.request(handle).unwrap();
        let before = (request.consumed_tokens, request.generated_tokens);
        let mut records = vec![CompletionRecord::default(); scheduler.limits.request_capacity()];
        records[handle.slot as usize] = CompletionRecord {
            generation: handle.generation as i64, submission_sequence: fence.0 as i64,
            consumed_tokens: before.0 as i64 + consumed, generated_tokens: before.1 as i64 + emitted,
            token_id: if emitted == 0 { -1 } else { 99 }, status: 2, ..Default::default()
        };
        assert!(scheduler.complete(fence, &records, gpu_time(MS)).is_err());
        let request = scheduler.request(handle).unwrap();
        assert_eq!((request.consumed_tokens, request.generated_tokens), before);
        assert!(scheduler.submissions.contains_key(&fence));
    }
}

#[test]
fn registered_ragged_graphs_preserve_physical_width_above_average_row_budget() {
    use crate::execution::PrefixAllocation;
    for (batch, packed) in [(4, 5), (32, 128)] {
        for allocation in [PrefixAllocation::Host, PrefixAllocation::Gpu] {
            let mut scheduler = engine(batch, true);
            scheduler.enable_speculation(&[1, 8]).unwrap();
            let mut graphs = super::tests::duration_graphs(batch);
            graphs.retain(|graph| graph.kind != GraphKind::Speculative || graph.token_capacity == 1);
            for graph in &mut graphs { graph.estimated_duration_ns = 10 * MS; }
            graphs.push(crate::execution::GraphDescriptor { grammar_delivery: false, output_bindings: vec![], tuned_bindings: vec![],
                name: format!("speculative-b{batch}-d7-w8-p{packed}"),
                kind: GraphKind::Speculative, sampling_mode: SamplingMode::General,
                confidence_width: if allocation == PrefixAllocation::Gpu { 7 } else { 0 },
                draft_tokens: 7, handle: 1, batch_capacity: batch, token_capacity: 8,
                packed_token_capacity: packed, prefill_capacity: 0,
                estimated_duration_ns: MS, input_bindings: vec![],
            });
            scheduler.measured_graph_durations(&graphs).unwrap();
            scheduler.capabilities.speculative_allocations = vec![(batch, 7, 8, packed, allocation)];
            let registered: Vec<_> = [1, 2, 4, 6, 8, 12, 16, 24, 32, 64].into_iter()
                .take_while(|&capacity| capacity <= batch).map(|capacity| (capacity, 1))
                .chain(std::iter::once((batch, 8))).collect();
            scheduler.speculative_graphs(&registered).unwrap();
            for id in 0..batch {
                let handle = add(&mut scheduler, id as u32, 64, 32);
                let request = scheduler.request_mut(handle).unwrap();
                request.phase = RequestPhase::Decode;
                request.consumed_tokens = 64;
                request.scheduled_consumed = 64;
                request.generated_tokens = 1;
            }
            let plan = scheduler.plan().unwrap();
            assert_eq!((plan.batch_capacity, plan.draft_tokens, plan.token_capacity,
                plan.packed_token_capacity), (batch, 7, 8, packed));
            assert_eq!(plan.lanes.len(), batch);
            plan.validate_mixed().unwrap();
            match allocation {
                PrefixAllocation::Host => assert_eq!(plan.lanes.iter().map(|lane| lane.tokens).sum::<usize>(), packed),
                PrefixAllocation::Gpu => assert!(plan.lanes.iter().all(|lane| lane.tokens == 8)),
            }
        }
    }
}

#[test]
fn width_one_gpu_prefix_round_completes_without_a_confidence_sidecar() {
    let mut scheduler = engine(1, true);
    scheduler.fixed_speculative_width(Some(1)).unwrap();
    scheduler.capabilities.speculative_allocations = vec![(1, 0, 1, 1, crate::execution::PrefixAllocation::Gpu)];
    let handle = add(&mut scheduler, 5, 64, 32);
    ready(&mut scheduler, &[handle]);
    let plan = scheduler.plan().unwrap();
    assert_eq!((plan.draft_tokens, plan.token_capacity, plan.packed_token_capacity), (0, 1, 1));
    let fence = Fence(scheduler.submitted.0 + 1);
    scheduler.commit(&plan, fence).unwrap();
    let records = completion_records(&scheduler, &plan, fence, 0);
    assert_eq!(scheduler.complete(fence, &records, gpu_time(MS)).unwrap().len(), 1);
}

fn fixed_host_round_engine(batch: usize, packed: usize) -> RequestScheduler {
    let mut scheduler = engine(4, true);
    scheduler.fixed_speculative_width(Some(8)).unwrap();
    let mut graphs = super::tests::duration_graphs(4);
    for graph in &mut graphs { graph.estimated_duration_ns = 10 * MS; }
    graphs.push(crate::execution::GraphDescriptor { grammar_delivery: false, output_bindings: vec![], tuned_bindings: vec![], confidence_width: 0,
        name: format!("speculative-b{batch}-d7-w8-p{packed}"), kind: GraphKind::Speculative,
        sampling_mode: SamplingMode::General, draft_tokens: 7, handle: 1,
        batch_capacity: batch, token_capacity: 8, packed_token_capacity: packed,
        prefill_capacity: 0, estimated_duration_ns: MS, input_bindings: vec![] });
    scheduler.measured_graph_durations(&graphs).unwrap();
    scheduler
}

fn fixed_host_requests(scheduler: &mut RequestScheduler, tails: &[u32]) -> Vec<RequestHandle> {
    tails.iter().enumerate().map(|(id, &tail)| {
        let handle = add(scheduler, id as u32 + 1, 64, tail + 1);
        let request = scheduler.request_mut(handle).unwrap();
        request.phase = RequestPhase::Decode;
        request.consumed_tokens = 64;
        request.scheduled_consumed = 64;
        request.generated_tokens = 1;
        handle
    }).collect()
}

#[test]
fn fixed_host_round_does_not_shorten_prefixes_to_enter_a_smaller_physical_graph() {
    let mut scheduler = fixed_host_round_engine(4, 5);
    fixed_host_requests(&mut scheduler, &[8, 8]);
    let plan = scheduler.plan().unwrap();
    assert_eq!(plan.token_capacity, 8);
    assert_eq!(plan.lanes.len(), 2);
    assert!(plan.lanes.iter().all(|lane| lane.tokens == 8));
    assert!(plan.packed_token_capacity >= 16);
    let (values, age, _) = scheduler.lane_values(0);
    let mut candidates = Vec::new();
    scheduler.packed_round_candidates(&mut candidates, &values, age, false);
    assert!(!candidates.iter().any(|candidate| candidate.batch == 4 && candidate.packed_token_capacity == 5));
}

#[test]
fn fixed_host_round_selects_complete_request_tails_that_fit_the_physical_budget() {
    let mut scheduler = fixed_host_round_engine(4, 5);
    let handles = fixed_host_requests(&mut scheduler, &[8, 2, 3]);
    assert_eq!(scheduler.speculative_duration(scheduler.request(handles[1]).unwrap(), 4, 8), Some(MS));
    let plan = scheduler.plan().unwrap();
    assert_eq!((plan.token_capacity, plan.packed_token_capacity), (8, 5));
    assert_eq!(plan.lanes.iter().map(|lane| (lane.request, lane.tokens)).collect::<Vec<_>>(),
        vec![(handles[1], 2), (handles[2], 3)]);
    scheduler.commit(&plan, Fence(1)).unwrap();
    assert_eq!(scheduler.pending_token_ceiling(handles[0]), 0);
    assert_eq!(scheduler.pending_token_ceiling(handles[1]), 2);
    assert_eq!(scheduler.pending_token_ceiling(handles[2]), 3);
}

#[test]
fn fixed_host_cohort_competes_by_full_prefix_utility_within_the_row_budget() {
    let mut scheduler = fixed_host_round_engine(4, 8);
    let handles = fixed_host_requests(&mut scheduler, &[8, 4, 3, 1]);
    let mut values = [utility::LaneValue::default(); REQUEST_LANES];
    for (handle, value) in handles.iter().zip([11.0, 6.0, 5.0, 1.0]) {
        let request = scheduler.request(*handle).unwrap();
        let length = (request.max_new_tokens - request.generated_tokens) as usize;
        values[handle.slot as usize].output_token = value / scheduler.expected_speculative_tokens(request, 4, length);
    }
    let mut candidates = Vec::new();
    scheduler.packed_round_candidates(&mut candidates, &values, 0.0, false);
    let candidate = candidates.iter().find(|candidate|
        candidate.batch == 4 && candidate.packed_token_capacity == 8).unwrap();
    let expected = handles[1..].iter().fold(0, |mask, handle| mask | 1 << handle.slot);
    assert_eq!(candidate.mask, expected);
    let lengths = scheduler.round_lengths(candidate.mask, candidate.batch, candidate.draft_tokens,
        candidate.capacity, candidate.packed_token_capacity);
    assert_eq!(handles.iter().map(|handle| lengths[handle.slot as usize]).collect::<Vec<_>>(), [0, 4, 3, 1]);
}

#[test]
fn fixed_host_speculative_duration_ignores_unmeasured_same_width_sibling() {
    let mut scheduler = engine(4, true);
    scheduler.fixed_speculative_width(Some(8)).unwrap();
    let mut graphs = super::tests::duration_graphs(4);
    for graph in &mut graphs {
        graph.estimated_duration_ns = if graph.kind == GraphKind::Speculative
            && graph.batch_capacity == 4
            && graph.token_capacity == 8
        {
            0
        } else {
            10 * MS
        };
    }
    graphs.push(crate::execution::GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
        tuned_bindings: vec![],
        confidence_width: 0,
        name: "speculative-b4-d7-w8-p5".into(),
        kind: GraphKind::Speculative,
        sampling_mode: SamplingMode::General,
        draft_tokens: 7,
        handle: 1,
        batch_capacity: 4,
        token_capacity: 8,
        packed_token_capacity: 5,
        prefill_capacity: 0,
        estimated_duration_ns: MS,
        input_bindings: vec![],
    });
    scheduler.measured_graph_durations(&graphs).unwrap();
    let handles = fixed_host_requests(&mut scheduler, &[8, 2]);
    // Request with 2 remaining tokens fits both measured p=5 and unmeasured p=32;
    // the unmeasured sibling must not zero out the measured duration.
    assert_eq!(
        scheduler.speculative_duration(scheduler.request(handles[1]).unwrap(), 4, 8),
        Some(MS)
    );
    // Request with 8 remaining tokens only fits unmeasured p=32, so it remains unmeasured.
    assert_eq!(
        scheduler.speculative_duration(scheduler.request(handles[0]).unwrap(), 4, 8),
        Some(0)
    );
}

#[test]
fn continuation_candidate_ignores_unmeasured_full_speculative_sibling() {
    let mut scheduler = engine(4, true);
    let mut graphs = super::tests::duration_graphs(4);
    for graph in &mut graphs {
        graph.estimated_duration_ns = match (graph.kind, graph.batch_capacity, graph.token_capacity) {
            (GraphKind::Snapshot, 1, 1) => MS,
            (GraphKind::Speculative, 4, 8) => 0,
            _ => 10 * MS,
        };
    }
    graphs.push(crate::execution::GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
        tuned_bindings: vec![],
        confidence_width: 0,
        name: "speculative-b4-d7-w8-p16".into(),
        kind: GraphKind::Speculative,
        sampling_mode: SamplingMode::General,
        draft_tokens: 7,
        handle: 1,
        batch_capacity: 4,
        token_capacity: 8,
        packed_token_capacity: 16,
        prefill_capacity: 0,
        estimated_duration_ns: 2 * MS,
        input_bindings: vec![],
    });
    scheduler.measured_graph_durations(&graphs).unwrap();
    let prompt = add(&mut scheduler, 1, 64, 128);
    initialize(&mut scheduler, prompt);
    let prefill = step(&mut scheduler, 0);
    assert_eq!(prefill.kind, GraphKind::Prefill);
    assert_eq!(scheduler.request(prompt).unwrap().phase, RequestPhase::Snapshot);
    assert_eq!(
        scheduler.request(prompt).unwrap().boundary_capture.unwrap().resume,
        RequestPhase::Decode
    );
    let (values, age_price, _) = scheduler.lane_values(0);
    let mut candidates = Vec::new();
    scheduler.candidates(&mut candidates, &values, age_price);
    let snapshot = candidates
        .iter()
        .find(|candidate| candidate.kind == GraphKind::Snapshot)
        .unwrap();
    // Unmeasured full b4w8p32 must not collapse the continuation horizon to 0 ns.
    assert_eq!(snapshot.rate.duration_ns, MS + 2 * MS);
}

#[test]
#[ignore = "manual CPU scheduler planning measurement"]
fn mixed_tail_planning_cpu_measurement() {
    use std::time::Instant;

    for (active, shapes) in [(32, vec![(1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (1, 7), (1, 8), (2, 3), (2, 4), (2, 5), (2, 6), (2, 7), (2, 8), (2, 9), (2, 11), (2, 13), (2, 16), (4, 5), (4, 6), (4, 7), (4, 8), (4, 10), (4, 11), (4, 13), (4, 16), (4, 20), (4, 25), (4, 28), (4, 32), (8, 9), (8, 10), (8, 12), (8, 15), (8, 19), (8, 24), (8, 27), (8, 31), (8, 39), (8, 44), (8, 50), (8, 64), (16, 17), (16, 19), (16, 22), (16, 28), (16, 32), (16, 36), (16, 41), (16, 47), (16, 54), (16, 61), (16, 78), (16, 88), (16, 100), (16, 128), (32, 33), (32, 39), (32, 46), (32, 55), (32, 65), (32, 77), (32, 91), (32, 108), (32, 128)]), (64, vec![(1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (1, 7), (1, 8), (2, 3), (2, 4), (2, 5), (2, 6), (2, 7), (2, 9), (2, 11), (2, 13), (2, 16), (4, 5), (4, 6), (4, 7), (4, 8), (4, 10), (4, 11), (4, 13), (4, 16), (4, 20), (4, 25), (4, 32), (8, 9), (8, 10), (8, 12), (8, 15), (8, 19), (8, 24), (8, 27), (8, 31), (8, 39), (8, 50), (8, 64), (16, 17), (16, 19), (16, 22), (16, 28), (16, 36), (16, 41), (16, 47), (16, 54), (16, 61), (16, 78), (16, 100), (16, 128), (32, 33), (32, 39), (32, 46), (32, 55), (32, 65), (32, 77), (32, 91), (32, 108), (32, 128), (64, 65), (64, 77), (64, 91), (64, 108), (64, 128)])] {
        for mode in ["fixed_host", "adaptive_host", "adaptive_gpu"] {
        let mut scheduler = engine(active, true);
        scheduler.enable_speculation(&[1, 8]).unwrap();
        if mode == "fixed_host" { scheduler.fixed_speculative_width(Some(8)).unwrap(); }
        let mut graphs = super::tests::duration_graphs(active);
        graphs.retain(|graph| graph.kind != GraphKind::Speculative || graph.token_capacity == 1);
        for &(batch, packed) in &shapes {
            graphs.push(crate::execution::GraphDescriptor { grammar_delivery: false, output_bindings: vec![], tuned_bindings: vec![], confidence_width: if mode == "adaptive_gpu" { 7 } else { 0 },
                name: format!("speculative-b{batch}-d7-w8-p{packed}"), kind: GraphKind::Speculative,
                sampling_mode: SamplingMode::General, draft_tokens: 7, handle: 1,
                batch_capacity: batch, token_capacity: 8, packed_token_capacity: packed,
                prefill_capacity: 0, estimated_duration_ns: MS + packed as u64 * 1_000,
                input_bindings: vec![] });
        }
        scheduler.measured_graph_durations(&graphs).unwrap();
        if mode == "adaptive_gpu" {
            scheduler.capabilities.speculative_allocations = shapes.iter()
                .map(|&(batch, packed)| (batch, 7, 8, packed, crate::execution::PrefixAllocation::Gpu)).collect();
        }
        let tails: Vec<_> = (0..active).map(|slot| 1 + (slot % 8) as u32).collect();
        fixed_host_requests(&mut scheduler, &tails);
        for _ in 0..3 { std::hint::black_box(scheduler.plan().unwrap()); }
        let mut durations = Vec::new();
        for _ in 0..30 {
            let start = Instant::now();
            std::hint::black_box(scheduler.plan().unwrap());
            durations.push(start.elapsed().as_nanos() as u64);
        }
        durations.sort_unstable();
        println!("{mode}_plan C={active} W=8 max_P=128 wider_graphs=64 cyclic_tails=1..8 iterations=30 ns min={} median={} p90={} max={}",
            durations[0], durations[15], durations[27], durations[29]);
        }
    }
}


#[test]
fn fixed_host_cohort_enforces_lane_capacity_when_three_short_tails_would_be_more_valuable() {
    let mut scheduler = fixed_host_round_engine(2, 8);
    let handles = fixed_host_requests(&mut scheduler, &[4, 3, 1, 1]);
    let mut values = [utility::LaneValue::default(); REQUEST_LANES];
    for (handle, value) in handles.iter().zip([6.0, 5.0, 4.0, 4.0]) {
        let request = scheduler.request(*handle).unwrap();
        let length = (request.max_new_tokens - request.generated_tokens) as usize;
        values[handle.slot as usize].output_token = value / scheduler.expected_speculative_tokens(request, 2, length);
    }
    let mut candidates = Vec::new();
    scheduler.packed_round_candidates(&mut candidates, &values, 0.0, false);
    let candidate = candidates.iter().find(|candidate|
        candidate.batch == 2 && candidate.packed_token_capacity == 8).unwrap();
    assert_eq!(candidate.mask, (1 << handles[0].slot) | (1 << handles[1].slot));
}


#[test]
fn gpu_round_reassigns_a_finished_lanes_physical_row_to_a_progressing_request() {
    let mut scheduler = joined_round_engine(crate::execution::PrefixAllocation::Gpu);
    let handles = [add(&mut scheduler, 1, 64, 32), add(&mut scheduler, 2, 64, 32)];
    ready(&mut scheduler, &handles);
    let first = scheduler.plan().unwrap();
    let first_fence = Fence(scheduler.submitted.0 + 1);
    scheduler.commit(&first, first_fence).unwrap();
    let second = scheduler.plan().unwrap();
    assert_eq!(second.packed_token_capacity, 5);
    assert_eq!(second.lanes.len(), 2);
    let second_fence = Fence(scheduler.submitted.0 + 1);
    scheduler.commit(&second, second_fence).unwrap();
    let mut records = completion_records(&scheduler, &first, first_fence, 0);
    records[handles[0].slot as usize].status = 2;
    records[handles[0].slot as usize].vector.as_mut().unwrap().offered_drafts = 1;
    records[handles[1].slot as usize].vector.as_mut().unwrap().offered_drafts = 2;
    scheduler.complete_packed_round(first_fence, &records, gpu_time(MS), &vec![vec![0.5; 15]; 2]).unwrap();
    let request = scheduler.request(handles[0]).unwrap();
    let finished = CompletionRecord {
        generation: handles[0].generation as i64, submission_sequence: second_fence.0 as i64,
        consumed_tokens: request.consumed_tokens as i64, generated_tokens: request.generated_tokens as i64,
        token_id: -1, status: 2,
        vector: Some(TokenVector { verification_width: 8, draft_cache_consumed: -1,
            ..Default::default() }), ..Default::default()
    };
    let mut records = completion_records(&scheduler, &second, second_fence, 0);
    records[handles[0].slot as usize] = finished;
    records[handles[1].slot as usize].vector.as_mut().unwrap().offered_drafts = 4;
    let output = scheduler.complete_packed_round(second_fence, &records, gpu_time(MS), &[vec![0.0; 15], vec![0.5; 15]]).unwrap();
    assert_eq!(output.len(), 1);
    assert_eq!(output[0].request, handles[1]);
    assert_eq!(scheduler.request(handles[0]).unwrap().pending, 0);
}

#[test]
fn cached_host_prefix_ranks_match_greedy_allocation_for_every_small_cohort_order() {
    for alpha in [0.5, 1.0, 2.0] {
        for tails in [[8, 4, 3, 1], [2, 8, 1, 6], [1, 1, 1, 1]] {
            let mut scheduler = engine(4, true);
            scheduler.configure_policy(PolicyConfig { adaptive_verification_alpha: alpha, ..PolicyConfig::default() }).unwrap();
            let handles = fixed_host_requests(&mut scheduler, &tails);
            for (index, handle) in handles.iter().enumerate() {
                let profile = &mut scheduler.request_mut(*handle).unwrap().acceptance;
                let probability = [0.1, 0.9, 0.5, 0.5][index];
                let survival: [f32; 15] = std::array::from_fn(|depth| (probability as f32).powi(depth as i32 + 1));
                for _ in 0..8 { profile.observe(1, 7, 0, true, Some(&survival)); }
            }
            let available: Vec<_> = handles.iter().map(|handle| handle.slot as usize).collect();
            for weights in [[1.0; 4], [1.0, 2.0, 0.0, 3.0]] {
                let mut values = [utility::LaneValue::default(); REQUEST_LANES];
                for (&slot, weight) in available.iter().zip(weights) { values[slot].output_token = weight; }
                for optimistic in [false, true] {
                    let ranking = scheduler.host_prefix_ranking(&available, 4, 7, 8, &values, optimistic);
                    for a in 0..4 { for b in 0..4 { for c in 0..4 { for d in 0..4 {
                        let order = [a, b, c, d];
                        if order.iter().fold(0, |mask, index| mask | 1 << index) != 15 { continue; }
                        for budget in [4, 5, 8, 13, 20, 32] {
                            let mut frontier = std::collections::BinaryHeap::new();
                            let mut lengths = [0; REQUEST_LANES];
                            let mut mask = 0;
                            for (count, index) in order.into_iter().enumerate() {
                                let slot = available[index];
                                mask |= 1 << slot;
                                ranking.extend_cohort(slot, &mut lengths, &mut frontier, budget - count - 1);
                                let reference = scheduler.prefix_lengths_with_values(mask, 4, 7, 8, budget,
                                    false, &values, optimistic);
                                assert_eq!(lengths, reference, "alpha={alpha} tails={tails:?} weights={weights:?} order={order:?} budget={budget} optimistic={optimistic}");
                            }
                        }
                    } } } }
                }
            }
        }
    }
}

fn single_lane_packed_engine(page_tokens: usize) -> RequestScheduler {
    let mut scheduler = engine_with_geometry(1, true, page_tokens, None);
    scheduler.enable_speculation(&[1, 8]).unwrap();
    let mut graphs = super::tests::duration_graphs(1);
    for graph in &mut graphs { graph.estimated_duration_ns = 10 * MS; }
    graphs.push(crate::execution::GraphDescriptor { grammar_delivery: false, output_bindings: vec![], tuned_bindings: vec![], confidence_width: 7,
        name: "speculative-b1-d7-w8-p3".into(), kind: GraphKind::Speculative,
        sampling_mode: SamplingMode::General, draft_tokens: 7, handle: 1,
        batch_capacity: 1, token_capacity: 8, packed_token_capacity: 3,
        prefill_capacity: 0, estimated_duration_ns: MS, input_bindings: vec![] });
    scheduler.measured_graph_durations(&graphs).unwrap();
    scheduler.capabilities.speculative_allocations = vec![(1, 7, 8, 3, crate::execution::PrefixAllocation::Gpu)];
    scheduler
}

fn packed_completion_records(scheduler: &RequestScheduler, plan: &ScheduledPlan,
    fence: Fence, accepted: usize) -> Vec<CompletionRecord> {
    let mut records = completion_records(scheduler, plan, fence, accepted);
    for lane in &plan.lanes {
        records[lane.request.slot as usize].vector.as_mut().unwrap().offered_drafts =
            lane.tokens.min(plan.packed_token_capacity).saturating_sub(1) as i64;
    }
    records
}

#[test]
fn pending_packed_output_bound_preserves_wider_rounds_with_nine_tokens_remaining() {
    let mut scheduler = single_lane_packed_engine(64);
    let handle = add(&mut scheduler, 5, 64, 10);
    ready(&mut scheduler, &[handle]);
    let start = scheduler.request(handle).unwrap().consumed_tokens;
    assert_eq!(scheduler.request(handle).unwrap().generated_tokens, 1);
    let first = scheduler.plan().unwrap();
    assert_eq!((first.token_capacity, first.packed_token_capacity, first.lanes[0].tokens), (8, 3, 8));
    let first_fence = Fence(scheduler.submitted.0 + 1);
    scheduler.commit(&first, first_fence).unwrap();
    assert_eq!(scheduler.pending_token_ceiling(handle), 3);
    assert_eq!(scheduler.request(handle).unwrap().scheduled_consumed, start + 3);
    let second = scheduler.plan().unwrap();
    assert_eq!((second.token_capacity, second.packed_token_capacity, second.lanes[0].tokens), (8, 3, 6));
    assert_eq!(second.lanes[0].start_position, start + 3);
    let second_fence = Fence(scheduler.submitted.0 + 1);
    scheduler.commit(&second, second_fence).unwrap();
    assert_eq!(scheduler.pending_token_ceiling(handle), 6);
    assert_eq!(scheduler.request(handle).unwrap().scheduled_consumed, start + 6);
    for (plan, fence) in [(&first, first_fence), (&second, second_fence)] {
        scheduler.advance_to(scheduler.submissions[&fence].expected_finish_ns).unwrap();
        let records = packed_completion_records(&scheduler, plan, fence, 2);
        scheduler.complete_packed_round(fence, &records, gpu_time(MS), &[vec![0.5; 15]]).unwrap();
    }
    let tail = scheduler.plan().unwrap();
    assert_eq!((tail.token_capacity, tail.lanes[0].tokens), (8, 3));
    let fence = Fence(scheduler.submitted.0 + 1);
    scheduler.commit(&tail, fence).unwrap();
    assert!(scheduler.plan().is_none());
    let records = packed_completion_records(&scheduler, &tail, fence, 2);
    scheduler.complete_packed_round(fence, &records, gpu_time(MS), &[vec![0.5; 15]]).unwrap();
    let request = scheduler.request(handle).unwrap();
    assert_eq!(request.generated_tokens, request.max_new_tokens);
    assert_eq!(request.pending, 0);
}

#[test]
fn pending_packed_context_bound_keeps_full_execution_prefix_inside_the_context() {
    let mut scheduler = single_lane_packed_engine(4);
    scheduler.limits.max_sequence_tokens = 576;
    scheduler.capabilities.draft_pages_per_request = 2;
    let handle = add(&mut scheduler, 5, 568, 8);
    ready(&mut scheduler, &[handle]);
    let first = scheduler.plan().unwrap();
    assert_eq!((first.token_capacity, first.lanes[0].tokens), (8, 7));
    let first_fence = Fence(scheduler.submitted.0 + 1);
    scheduler.commit(&first, first_fence).unwrap();
    assert_eq!(scheduler.request(handle).unwrap().scheduled_consumed, 571);
    let second = scheduler.plan().unwrap();
    assert_eq!((second.token_capacity, second.lanes[0].start_position, second.lanes[0].tokens), (8, 571, 4));
    assert!(second.lanes[0].start_position + second.lanes[0].tokens as u64 <= 576);
    scheduler.commit(&second, Fence(first_fence.0 + 1)).unwrap();
    assert_eq!(scheduler.request(handle).unwrap().scheduled_consumed, 574);
}

#[test]
fn pending_packed_advance_keeps_full_page_and_draft_storage_fenced() {
    let mut scheduler = single_lane_packed_engine(4);
    scheduler.capabilities.draft_pages_per_request = 2;
    let handle = add(&mut scheduler, 5, 64, 10);
    ready(&mut scheduler, &[handle]);
    let first = scheduler.plan().unwrap();
    let first_fence = Fence(scheduler.submitted.0 + 1);
    scheduler.commit(&first, first_fence).unwrap();
    let live = scheduler.request(handle).unwrap();
    let prefix_pages = live.prefix_tokens as usize / 4;
    let first_touch = first.lanes[0].start_position as usize + first.lanes[0].tokens;
    assert_eq!(live.private_pages.len(), first_touch.div_ceil(4) - prefix_pages + 2);
    assert!(live.scheduled_consumed < first_touch as u64);
    let second = scheduler.plan().unwrap();
    let second_fence = Fence(scheduler.submitted.0 + 1);
    scheduler.commit(&second, second_fence).unwrap();
    let second_touch = second.lanes[0].start_position as usize + second.lanes[0].tokens;
    let expected_private = second_touch.div_ceil(4) - prefix_pages + 2;
    assert_eq!(scheduler.request(handle).unwrap().private_pages.len(), expected_private);
    let records = packed_completion_records(&scheduler, &first, first_fence, 0);
    scheduler.complete_packed_round(first_fence, &records, gpu_time(MS), &[vec![0.5; 15]]).unwrap();
    let live = scheduler.request(handle).unwrap();
    assert_eq!(live.scheduled_consumed, live.consumed_tokens + 3);
    assert_eq!(live.private_pages.len(), expected_private);
    let records = packed_completion_records(&scheduler, &second, second_fence, 2);
    let held = live.private_pages.len() + live.reserved_pages.len();
    let free = scheduler.free_pages.len();
    scheduler.cancel(handle).unwrap();
    assert_eq!(scheduler.free_pages.len(), free);
    scheduler.complete_packed_round(second_fence, &records, gpu_time(MS), &[vec![0.5; 15]]).unwrap();
    assert_eq!(scheduler.free_pages.len(), free + held);
}

#[test]
fn sixteen_wide_round_commits_fifteen_drafts_and_respects_output_limit() {
    for remaining in [1usize, 8, 16] {
        let mut s = engine(1, false);
        s.enable_speculation(&[1, 8, 16]).unwrap();
        s.fixed_speculative_width(Some(16)).unwrap();
        let mut graph = super::tests::duration_graphs(1).into_iter()
            .find(|g| g.kind == GraphKind::Speculative && g.token_capacity == 8).unwrap();
        graph.token_capacity = 16;
        graph.draft_tokens = 15;
        graph.packed_token_capacity = 16;
        let mut graphs = super::tests::duration_graphs(1);
        graphs.push(graph);
        s.measured_graph_durations(&graphs).unwrap();
        let handle = add(&mut s, 1, 64, (remaining + 1) as u32);
        ready(&mut s, &[handle]);
        let plan = s.plan().unwrap();
        assert_eq!(plan.token_capacity, 16);
        assert_eq!(plan.lanes[0].tokens, remaining);
        let fence = Fence(s.submitted.0 + 1);
        s.commit(&plan, fence).unwrap();
        let mut records = completion_records(&s, &plan, fence, 15);
        records[handle.slot as usize].vector.as_mut().unwrap().offered_drafts = (remaining - 1) as i64;
        s.complete(fence, &records, gpu_time(MS)).unwrap();
        assert_eq!(s.request(handle).unwrap().generated_tokens, (remaining + 1) as u32);
    }
}

#[test]
fn fixed_host_prefixes_preserve_lengths_above_255() {
    let fixture = engine(1, false);
    let mut capabilities = fixture.capabilities.clone();
    capabilities.completion_token_capacity = 257;
    let mut scheduler = RequestScheduler::new([0; 32], fixture.limits.clone(), capabilities).unwrap();
    scheduler.enable_speculation(&[1, 257]).unwrap();
    scheduler.fixed_speculative_width(Some(257)).unwrap();
    let graphs = vec![crate::execution::GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
        tuned_bindings: vec![], confidence_width: 0, name: "speculative-b1-d256-w257-p257".into(),
        kind: GraphKind::Speculative, sampling_mode: SamplingMode::General, draft_tokens: 256,
        handle: 1, batch_capacity: 1, token_capacity: 257, packed_token_capacity: 257,
        prefill_capacity: 0, estimated_duration_ns: MS, input_bindings: vec![],
    }];
    scheduler.measured_graph_durations(&graphs).unwrap();
    let handles = fixed_host_requests(&mut scheduler, &[257]);
    let plan = scheduler.plan().unwrap();
    assert_eq!(plan.kind, GraphKind::Speculative);
    assert_eq!(plan.lanes[0].request, handles[0]);
    assert_eq!(plan.lanes[0].tokens, 257);
    assert_eq!(plan.token_capacity, 257);
}

fn prefill_catalog_engine(
    limits: SchedulerLimits,
    prefill: &[usize],
    terminal: &[usize],
    measured: bool,
    prefill_ns: impl Fn(usize) -> u64,
    terminal_ns: impl Fn(usize) -> u64,
) -> RequestScheduler {
    let mut s = RequestScheduler::new(
        [7; 32],
        limits,
        SchedulerCapabilities {
            completion_token_capacity: 16,
            vocabulary: 1024,
            page_tokens: 64,
            vision: crate::model::VisionCapabilities::disabled(),
            extra_features_per_image: 0,
            draft_pages_per_request: 0,
            completion_inputs: vec![],
            async_grammar_graphs: vec![],
            speculative_allocations: vec![],
            state_rows_per_request: None,
            core_parameters: vec![],
        },
    )
    .unwrap();
    s.prefill_graphs(prefill).unwrap();
    s.terminal_prefill_graphs(terminal).unwrap();
    let mut graphs = super::tests::duration_graphs(1);
    graphs.retain(|g| g.kind != GraphKind::Prefill && g.kind != GraphKind::TerminalPrefill);
    for (kind, prefix, base, capacities, duration_ns) in [
        (GraphKind::Prefill, "prefill", 100, prefill, &prefill_ns as &dyn Fn(usize) -> u64),
        (GraphKind::TerminalPrefill, "terminal-prefill", 1000, terminal, &terminal_ns as &dyn Fn(usize) -> u64),
    ] {
        for &capacity in capacities {
            graphs.push(crate::execution::GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
                tuned_bindings: vec![],
                confidence_width: 0,
                name: format!("{prefix}-{capacity}"),
                kind,
                sampling_mode: SamplingMode::General,
                draft_tokens: 0,
                handle: base + capacity,
                batch_capacity: 1,
                token_capacity: capacity,
                packed_token_capacity: 0,
                prefill_capacity: 0,
                estimated_duration_ns: duration_ns(capacity),
                input_bindings: vec![],
            });
        }
    }
    if measured {
        s.measured_graph_durations(&graphs).unwrap();
    } else {
        s.graph_durations(&graphs).unwrap();
    }
    s
}

fn engine_with_terminal_prefill(terminal_capacities: &[usize]) -> RequestScheduler {
    prefill_catalog_engine(
        SchedulerLimits {
            max_active: 1,
            request_slots: 1,
            max_sequence_tokens: 8192,
            prefill_chunk_size: 512,
            pages: 1024,
            snapshots: 256,
        },
        &[64, 128, 256, 512],
        terminal_capacities,
        true,
        |capacity| (capacity as u64 / 64 + 1) * MS,
        |capacity| (capacity as u64 / 64 + 4) * MS,
    )
}

fn run_prefill_sequence(
    s: &mut RequestScheduler,
    handle: RequestHandle,
) -> Vec<(GraphKind, usize, usize)> {
    let init = s.plan().unwrap();
    assert_eq!(init.kind, GraphKind::Init);
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&init, fence).unwrap();
    complete(s, &init, fence, 0, false);

    let mut steps = Vec::new();
    loop {
        let plan = s.plan().unwrap();
        if !plan.kind.is_prefill() {
            break;
        }
        steps.push((plan.kind, plan.token_capacity, plan.lanes[0].tokens));
        let fence = Fence(s.submitted.0 + 1);
        s.commit(&plan, fence).unwrap();
        complete(s, &plan, fence, 0, false);
        if s.request(handle).unwrap().phase != RequestPhase::Prefill {
            break;
        }
    }
    steps
}

#[test]
fn terminal_prefill_falls_back_to_prefill_when_unavailable() {
    let mut s = engine_with_terminal_prefill(&[]);
    let handle = add(&mut s, 1, 1024, 4);
    let steps = run_prefill_sequence(&mut s, handle);
    assert_eq!(
        steps,
        vec![
            (GraphKind::Prefill, 512, 512),
            (GraphKind::Prefill, 512, 512),
        ]
    );
}

#[test]
fn terminal_prefill_selects_last_chunk_and_protects_small_tail_window() {
    // 1536 = 3 * 512: first two chunks run encoder-only Prefill, final chunk runs TerminalPrefill.
    let mut s = engine_with_terminal_prefill(&[256, 512]);
    let handle = add(&mut s, 1, 1536, 4);
    assert_eq!(
        run_prefill_sequence(&mut s, handle),
        vec![
            (GraphKind::Prefill, 512, 512),
            (GraphKind::Prefill, 512, 512),
            (GraphKind::TerminalPrefill, 512, 512),
        ]
    );

    // 640 = 512 + 128 when TerminalPrefill(512) beats smaller chunks per token:
    // chunk 0 leaves 128 <= window (128), so chunk 0 uses TerminalPrefill(512) to populate
    // the tail SWA state; chunk 1 falls back to Prefill(128) (absent from terminal catalog).
    let mut s = engine_with_terminal_prefill(&[256, 512]);
    set_cost(&mut s, GraphKind::TerminalPrefill, 1, 512, 9 * MS);
    let handle = add(&mut s, 2, 640, 4);
    assert_eq!(
        run_prefill_sequence(&mut s, handle),
        vec![
            (GraphKind::TerminalPrefill, 512, 512),
            (GraphKind::Prefill, 128, 128),
        ]
    );

    // 640 = 512 + 128 when encoder-only Prefill(256) beats TerminalPrefill(512) per token:
    // chunk 0 runs Prefill(256) (leaving 384 > 128), then chunk 1 runs TerminalPrefill(512)
    // (384 > 128 -> fresh SWA boundary). Still never leaves <= 128 tokens after an encoder-only chunk.
    let mut s = engine_with_terminal_prefill(&[256, 512]);
    let handle = add(&mut s, 4, 640, 4);
    assert_eq!(
        run_prefill_sequence(&mut s, handle),
        vec![
            (GraphKind::Prefill, 256, 256),
            (GraphKind::TerminalPrefill, 512, 384),
        ]
    );

    // 641 = 512 + 129: chunk 0 leaves 129 > window (128), so chunk 0 runs encoder-only Prefill;
    // chunk 1 has 129 tokens and runs TerminalPrefill(256) with a fresh SWA replay boundary.
    let mut s = engine_with_terminal_prefill(&[256, 512]);
    let handle = add(&mut s, 3, 641, 4);
    assert_eq!(
        run_prefill_sequence(&mut s, handle),
        vec![
            (GraphKind::Prefill, 512, 512),
            (GraphKind::TerminalPrefill, 256, 129),
        ]
    );
}

#[test]
fn terminal_prefill_runs_at_checkpoint_boundary_cut() {
    let mut s = engine_with_terminal_prefill(&[256, 512]);
    s.configure_policy(PolicyConfig {
        checkpoint_extra_work_fraction: 0.2,
        ..Default::default()
    })
    .unwrap();
    let handle = s
        .admit(RequestSpec {
            prompt: vec![9; 1536],
            message_boundaries: vec![512],
            conditioning: vec![],
            max_new_tokens: 4,
            grammar_constrained: false,
            prompt_logprobs: false,
            prefill_only: false,
            growable_output: false,
            preserve_message_anchor: false,
            cache_write_policy: Default::default(),
        })
        .unwrap();
    let init = s.plan().unwrap();
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&init, fence).unwrap();
    complete(&mut s, &init, fence, 0, false);

    // Chunk 0 terminates at message boundary 512 -> must run TerminalPrefill before Snapshot.
    let first = s.plan().unwrap();
    assert_eq!((first.kind, first.token_capacity, first.lanes[0].tokens), (GraphKind::TerminalPrefill, 512, 512));
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&first, fence).unwrap();
    complete(&mut s, &first, fence, 0, false);

    let snap = s.plan().unwrap();
    assert_eq!(snap.kind, GraphKind::Snapshot);
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&snap, fence).unwrap();
    complete(&mut s, &snap, fence, 0, false);

    // Chunk 1 (512..1024) has 512 remaining > 128 -> encoder-only Prefill.
    let second = s.plan().unwrap();
    assert_eq!((second.kind, second.token_capacity, second.lanes[0].tokens), (GraphKind::Prefill, 512, 512));
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&second, fence).unwrap();
    complete(&mut s, &second, fence, 0, false);

    // Chunk 2 (1024..1536) is the terminal prompt chunk -> TerminalPrefill.
    let third = s.plan().unwrap();
    assert_eq!((third.kind, third.token_capacity, third.lanes[0].tokens), (GraphKind::TerminalPrefill, 512, 512));
    assert_eq!(third.lanes[0].request, handle);
}

#[test]
fn terminal_prefill_rejects_invalid_capacities_and_post_admission_registration() {
    let mut s = engine(1, false);
    assert!(s.terminal_prefill_graphs(&[0]).is_err());
    assert!(s.terminal_prefill_graphs(&[100]).is_err());
    assert!(s.terminal_prefill_graphs(&[256, 256]).is_err());
    assert!(s.terminal_prefill_graphs(&[1024]).is_err());
    s.terminal_prefill_graphs(&[256, 512]).unwrap();
    let _ = add(&mut s, 1, 64, 1);
    assert!(s.terminal_prefill_graphs(&[512]).is_err());
}

#[test]
fn terminal_prefill_rebases_service_price_when_rate_drops_from_intermediate_prefill() {
    let mut s = engine_with_terminal_prefill(&[256, 512]);
    set_cost(&mut s, GraphKind::Decode, 1, 1, 10 * MS);
    set_cost(&mut s, GraphKind::Prefill, 1, 128, 8 * MS);
    set_cost(&mut s, GraphKind::Prefill, 1, 256, 8 * MS);
    set_cost(&mut s, GraphKind::Prefill, 1, 512, 10 * MS);
    set_cost(&mut s, GraphKind::TerminalPrefill, 1, 256, 80 * MS);
    set_cost(&mut s, GraphKind::TerminalPrefill, 1, 512, 100 * MS);
    let prompt = add(&mut s, 1, 641, 16);
    let init = s.plan().unwrap();
    let init_fence = Fence(s.submitted.0 + 1);
    s.commit(&init, init_fence).unwrap();
    complete(&mut s, &init, init_fence, 0, false);

    // Run one fast intermediate Prefill chunk (512 tokens in 10 ms => 51.2 tok/ms).
    let first = s.plan().unwrap();
    assert_eq!((first.kind, first.token_capacity), (GraphKind::Prefill, 512));
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&first, fence).unwrap();
    s.advance_to(s.now_ns + 10 * MS).unwrap();
    complete_timed(&mut s, &first, fence, 0, true, gpu_time(10 * MS));

    // 129 tokens remain (> window 128), so TerminalPrefill(256) is required
    // (130 useful tokens in 80 ms => 1.625 tok/ms, >31x slower than intermediate Prefill).
    // Rebased prefill_token price must preserve normalized GPU-time share.
    let (values, _, scale) = s.lane_values(0);
    let unscaled_prefill_price = values[prompt.slot as usize].prefill_token * scale.exp();
    let expected = 1.0 + s.policy.token_fairness / (130.0 / 80.0);
    assert!(
        (unscaled_prefill_price - expected).abs() < 1e-6,
        "terminal prefill price should rebase to terminal feasible rate: got {unscaled_prefill_price}, expected {expected}"
    );

    // Completing TerminalPrefill moves through any prompt Snapshot to Decode and clears prefill_rate.
    let terminal = s.plan().unwrap();
    assert_eq!(
        (terminal.kind, terminal.token_capacity),
        (GraphKind::TerminalPrefill, 256)
    );
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&terminal, fence).unwrap();
    s.advance_to(s.now_ns + 80 * MS).unwrap();
    complete_timed(&mut s, &terminal, fence, 1, true, gpu_time(80 * MS));
    if s.request(prompt).unwrap().phase == RequestPhase::Snapshot {
        let snap = s.plan().unwrap();
        assert_eq!(snap.kind, GraphKind::Snapshot);
        let fence = Fence(s.submitted.0 + 1);
        s.commit(&snap, fence).unwrap();
        complete(&mut s, &snap, fence, 0, false);
    }
    assert_eq!(s.request(prompt).unwrap().phase, RequestPhase::Decode);
    let decode = s.plan().unwrap();
    assert_eq!(decode.kind, GraphKind::Decode);
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&decode, fence).unwrap();
    assert!(s.request(prompt).unwrap().accounting.service.prefill_rate.is_none());
}

#[test]
fn deferred_prefill_finish_early_skips_incomplete_terminal_snapshot() {
    let mut s = engine_with_terminal_prefill(&[256, 512]);
    let handle = add(&mut s, 1, 1536, 4);
    let init = s.plan().unwrap();
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&init, fence).unwrap();
    complete(&mut s, &init, fence, 0, false);

    // Chunk 0 runs non-terminal Prefill(512), leaving deferred continuation state.
    let first = s.plan().unwrap();
    assert_eq!((first.kind, first.token_capacity), (GraphKind::Prefill, 512));
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&first, fence).unwrap();
    assert!(s.request(handle).unwrap().deferred_prefill);
    complete(&mut s, &first, fence, 0, false);
    assert!(s.request(handle).unwrap().deferred_prefill);

    // Ending early during deferred prefill must not retain a snapshot of incomplete state.
    s.finish_early(handle, false).unwrap();
    let request = s.request(handle).unwrap();
    assert_eq!(request.phase, RequestPhase::Finishing);
    assert!(request.terminal_snapshot.is_none());
    assert!(s.finish(handle).unwrap().is_none());

    // After TerminalPrefill completes, deferred state clears and finish_early retains a snapshot.
    let second = add(&mut s, 2, 1024, 4);
    let init = s.plan().unwrap();
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&init, fence).unwrap();
    complete(&mut s, &init, fence, 0, false);
    for expected in [GraphKind::Prefill, GraphKind::TerminalPrefill] {
        let plan = s.plan().unwrap();
        assert_eq!((plan.kind, plan.token_capacity), (expected, 512));
        let fence = Fence(s.submitted.0 + 1);
        s.commit(&plan, fence).unwrap();
        complete(
            &mut s,
            &plan,
            fence,
            usize::from(expected == GraphKind::TerminalPrefill),
            false,
        );
    }
    assert!(!s.request(second).unwrap().deferred_prefill);
    s.finish_early(second, false).unwrap();
    let request = s.request(second).unwrap();
    assert_eq!(request.phase, RequestPhase::Snapshot);
    assert!(request.terminal_snapshot.is_some());
}

#[test]
fn deferred_prefill_requires_terminal_prefill_for_small_cuts_refresh_and_decode() {
    // Only capacity 512 has a TerminalPrefill graph (window = 256).
    let mut s = engine_with_terminal_prefill(&[512]);
    set_cost(&mut s, GraphKind::Snapshot, 1, 1, 10 * MS);
    let handle = s
        .admit(RequestSpec {
            prompt: vec![5; 1024],
            message_boundaries: vec![768, 1024],
            conditioning: vec![],
            max_new_tokens: 4,
            grammar_constrained: false,
            prompt_logprobs: false,
            prefill_only: false,
            growable_output: false,
            preserve_message_anchor: false,
            cache_write_policy: Default::default(),
        })
        .unwrap();
    initialize(&mut s, handle);

    // Chunk 0 (0..512) skips the expensive 768 cut and runs non-terminal Prefill(512).
    let first = s.plan().unwrap();
    assert_eq!(
        (first.kind, first.token_capacity, first.lanes[0].tokens),
        (GraphKind::Prefill, 512, 512)
    );
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&first, fence).unwrap();
    complete(&mut s, &first, fence, 0, false);
    assert!(s.request(handle).unwrap().deferred_prefill);
    assert!(s.allocate_terminal_capture(handle).unwrap().is_none());

    // Make Prefill(256) stale + refresh-ready while keeping Snapshot fresh and cheap so 768
    // becomes a cut (256 remaining, outside the terminal catalog [512]) and RefreshStart would
    // pick Prefill(256) if deferred_prefill were ignored.
    s.advance_to(s.now_ns + 60_000 * MS).unwrap();
    set_cost(&mut s, GraphKind::Snapshot, 1, 1, MS / 10);
    s.refresh.credit_ns = (100 * MS) as f64;

    let second = s.plan().unwrap();
    assert_eq!(
        (second.kind, second.token_capacity, second.lanes[0].tokens),
        (GraphKind::TerminalPrefill, 512, 256),
        "deferred_prefill must force TerminalPrefill even for a 256-token cut and stale Prefill(256)"
    );
    assert!(!matches!(second.origin, PlanOrigin::RefreshStart(_)));
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&second, fence).unwrap();
    // Completing TerminalPrefill clears deferred_prefill before the message Snapshot runs.
    complete(&mut s, &second, fence, 0, false);
    assert!(!s.request(handle).unwrap().deferred_prefill);
    assert_eq!(s.request(handle).unwrap().phase, RequestPhase::Snapshot);

    let snap = s.plan().unwrap();
    assert_eq!(snap.kind, GraphKind::Snapshot);
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&snap, fence).unwrap();
    complete(&mut s, &snap, fence, 0, false);

    // The remaining 256 tokens now run with deferred_prefill cleared (so RefreshStart may select
    // a smaller Prefill capacity) and enter Decode without deferred_prefill stuck true.
    while s.request(handle).unwrap().phase != RequestPhase::Decode {
        let step = s.plan().unwrap();
        let fence = Fence(s.submitted.0 + 1);
        s.commit(&step, fence).unwrap();
        let emitted = usize::from(
            step.kind.is_prefill()
                && step.lanes[0].start_position + step.lanes[0].tokens as u64 == 1024,
        );
        complete_timed(&mut s, &step, fence, emitted, false, gpu_time(MS));
    }
    let request = s.request(handle).unwrap();
    assert_eq!(request.phase, RequestPhase::Decode);
    assert!(!request.deferred_prefill);
}

#[test]
fn mixed_graphs_excluded_for_deferred_prefill_and_prompt_logprobs() {
    let mut s = engine(2, false);
    s.prefill_graphs(&[64, 128, 256, 512]).unwrap();
    s.terminal_prefill_graphs(&[256, 512]).unwrap();
    s.scored_prefill_graphs(&[64, 128, 256, 512]).unwrap();
    s.mixed_graphs(&[(2, 1, 512)]).unwrap();
    let mut graphs = super::tests::duration_graphs(2);
    graphs.retain(|g| g.kind != GraphKind::Prefill);
    for &capacity in &[64usize, 128, 256, 512] {
        graphs.push(crate::execution::GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
            tuned_bindings: vec![],
            confidence_width: 0,
            name: format!("prefill-{capacity}"),
            kind: GraphKind::Prefill,
            sampling_mode: SamplingMode::General,
            draft_tokens: 0,
            handle: 100 + capacity,
            batch_capacity: 1,
            token_capacity: capacity,
            packed_token_capacity: 0,
            prefill_capacity: 0,
            // Non-terminal-catalog shapes (64, 128) run all layers and cannot beat
            // Prefill(512) + TerminalPrefill(512) (49 ms) across a 1024-token prompt.
            estimated_duration_ns: if capacity < 256 { 10 * MS } else { (capacity as u64 / 64 + 1) * MS },
            input_bindings: vec![],
        });
        graphs.push(crate::execution::GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
            tuned_bindings: vec![],
            confidence_width: 0,
            name: format!("scored-prefill-{capacity}"),
            kind: GraphKind::ScoredPrefill,
            sampling_mode: SamplingMode::General,
            draft_tokens: 0,
            handle: 200 + capacity,
            batch_capacity: 1,
            token_capacity: capacity,
            packed_token_capacity: 0,
            prefill_capacity: 0,
            estimated_duration_ns: 20 * MS,
            input_bindings: vec![],
        });
    }
    for &capacity in &[256usize, 512] {
        graphs.push(crate::execution::GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
            tuned_bindings: vec![],
            confidence_width: 0,
            name: format!("terminal-prefill-{capacity}"),
            kind: GraphKind::TerminalPrefill,
            sampling_mode: SamplingMode::General,
            draft_tokens: 0,
            handle: 1000 + capacity,
            batch_capacity: 1,
            token_capacity: capacity,
            packed_token_capacity: 0,
            prefill_capacity: 0,
            estimated_duration_ns: 40 * MS,
            input_bindings: vec![],
        });
    }
    graphs.push(crate::execution::GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
        tuned_bindings: vec![],
        confidence_width: 0,
        name: "mixed-2-1-512".into(),
        kind: GraphKind::Mixed,
        sampling_mode: SamplingMode::General,
        draft_tokens: 0,
        handle: 2000,
        batch_capacity: 2,
        token_capacity: 1,
        packed_token_capacity: 0,
        prefill_capacity: 512,
        estimated_duration_ns: MS,
        input_bindings: vec![],
    });
    s.measured_graph_durations(&graphs).unwrap();

    // 1. prompt_logprobs requests exclude fast Mixed durations (1 ms) and price only ScoredPrefill (20 ms).
    let scored = s
        .admit(RequestSpec {
            prompt: vec![7; 512],
            message_boundaries: vec![],
            conditioning: vec![],
            max_new_tokens: 1,
            grammar_constrained: false,
            prompt_logprobs: true,
            prefill_only: false,
            growable_output: false,
            preserve_message_anchor: false,
            cache_write_policy: Default::default(),
        })
        .unwrap();
    let (scored_rate, _) = s.service_rates(s.request(scored).unwrap());
    let expected_scored_rate = 513.0 / 20.0;
    assert!(
        (scored_rate.unwrap() - expected_scored_rate).abs() < 1e-9,
        "prompt_logprobs service rate must exclude Mixed: got {scored_rate:?}, expected {expected_scored_rate}"
    );
    s.cancel(scored).unwrap();

    // 2. A deferred-prefill request excludes Mixed in service_rates and candidate generation.
    let decoder = add(&mut s, 10, 64, 8);
    let init = s.plan().unwrap();
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&init, fence).unwrap();
    complete(&mut s, &init, fence, 0, false);
    let pre = s.plan().unwrap();
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&pre, fence).unwrap();
    complete(&mut s, &pre, fence, 1, false);
    if s.request(decoder).unwrap().phase == RequestPhase::Snapshot {
        let snap = s.plan().unwrap();
        assert_eq!(snap.kind, GraphKind::Snapshot);
        let fence = Fence(s.submitted.0 + 1);
        s.commit(&snap, fence).unwrap();
        complete(&mut s, &snap, fence, 0, false);
    }
    assert_eq!(s.request(decoder).unwrap().phase, RequestPhase::Decode);

    let deferred = add(&mut s, 20, 1024, 4);
    let init = s.phase_plan(GraphKind::Init, Some(deferred));
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&init, fence).unwrap();
    complete(&mut s, &init, fence, 0, false);

    // Run non-terminal Prefill(512) to enter deferred_prefill state with 512 tokens remaining.
    let first = s.phase_plan(GraphKind::Prefill, Some(deferred));
    assert_eq!((first.kind, first.token_capacity), (GraphKind::Prefill, 512));
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&first, fence).unwrap();
    complete(&mut s, &first, fence, 0, false);
    assert!(s.request(deferred).unwrap().deferred_prefill);

    // Under an active age-priced decoder, deferred prefill with 512 tokens remaining can legally
    // chunk via non-terminal Prefill(256) (leaving 256 > window 128; 5 ms => 256/5), while still
    // excluding Mixed (1 ms => 513/1).
    let (deferred_rate, _) = s.service_rates(s.request(deferred).unwrap());
    let expected_deferred_rate = 256.0 / 5.0;
    assert!(
        (deferred_rate.unwrap() - expected_deferred_rate).abs() < 1e-9,
        "deferred prefill service rate must exclude Mixed: got {deferred_rate:?}, expected {expected_deferred_rate}"
    );

    // mixed_candidates must not pair the deferred-prefill request into a Mixed step.
    let (values, age_price, _) = s.lane_values(0);
    let mut mixed_out = Vec::new();
    s.mixed_candidates(&mut mixed_out, &values, age_price, false);
    assert!(
        mixed_out
            .iter()
            .all(|candidate| candidate.prefill_slot != Some(deferred.slot as usize)),
        "deferred prefill request must not appear as a Mixed prefill lane"
    );

    // Without active age-priced decoders, service_rates requires TerminalPrefill(512) (513/40).
    s.cancel(decoder).unwrap();
    let (solo_deferred_rate, _) = s.service_rates(s.request(deferred).unwrap());
    let expected_solo_rate = 513.0 / 40.0;
    assert!(
        (solo_deferred_rate.unwrap() - expected_solo_rate).abs() < 1e-9,
        "solo deferred prefill service rate must use TerminalPrefill(512): got {solo_deferred_rate:?}, expected {expected_solo_rate}"
    );
}

#[test]
fn short_prefill_tail_caps_service_price_on_decode_transition() {
    let mut s = engine(4, true);
    let caps = [128usize, 256, 512];
    s.prefill_graphs(&caps).unwrap();
    s.terminal_prefill_graphs(&caps).unwrap();
    let mut graphs = super::tests::duration_graphs(4);
    let terminal: Vec<_> = graphs
        .iter()
        .filter(|g| g.kind == GraphKind::Prefill && caps.contains(&g.token_capacity))
        .cloned()
        .map(|mut g| {
            g.kind = GraphKind::TerminalPrefill;
            g.name = format!("terminal-{}", g.token_capacity);
            g
        })
        .collect();
    graphs.extend(terminal);
    s.measured_graph_durations(&graphs).unwrap();
    for batch in [1usize, 2, 4] {
        set_cost(&mut s, GraphKind::Init, batch, 1, MS);
        set_cost(&mut s, GraphKind::Snapshot, batch, 1, 2 * MS);
        for &w in &[1usize, 2, 4, 8] {
            set_cost(&mut s, GraphKind::Speculative, batch, w, 8 * MS);
        }
    }
    set_cost(&mut s, GraphKind::TerminalPrefill, 1, 128, 25 * MS);
    s.configure_policy(PolicyConfig {
        checkpoint_extra_work_fraction: 1.0,
        ..Default::default()
    })
    .unwrap();
    let mut sp = super::tests::spec(30, 64);
    sp.message_boundaries = vec![28];
    let handle = s.admit(sp).unwrap();
    initialize(&mut s, handle);
    // Run 0..28 anchor chunk, anchor snapshot, and 2-token tail (3 useful tokens in 25 ms = 0.12 tok/ms).
    for _ in 0..3 {
        let plan = s.plan().unwrap();
        let dt = plan.estimated_duration_ns();
        let fence = Fence(s.submitted.0 + 1);
        s.commit(&plan, fence).unwrap();
        s.advance_to(s.now_ns + dt).unwrap();
        let mut records = completion_records(&s, &plan, fence, 0);
        if plan.kind == GraphKind::TerminalPrefill {
            let r = s.request(handle).unwrap();
            let lane = &plan.lanes[0];
            let end = lane.start_position + lane.tokens as u64;
            let emitted = u32::from(end == r.prompt_tokens as u64);
            records[handle.slot as usize].consumed_tokens = end as i64;
            records[handle.slot as usize].generated_tokens = (r.generated_tokens + emitted) as i64;
            records[handle.slot as usize].token_id = if emitted > 0 { 99 } else { -1 };
            records[handle.slot as usize].status = 1;
        }
        let out = s.complete(fence, &records, gpu_time(dt)).unwrap();
        for tok in out {
            s.published_output(tok.request, fence).unwrap();
        }
    }
    let req = s.request(handle).unwrap();
    assert_eq!(req.phase, RequestPhase::Decode);
    // The stored prefill normalizer is the padded tail's own rate, so entering decode is an
    // upward rate jump.
    let tail_rate = req.accounting.service.prefill_rate.unwrap();
    assert!(
        (tail_rate - 0.12).abs() < 1e-9,
        "prefill normalizer should be the 2-token padded tail rate: got {tail_rate}"
    );
    // The share accrued before the transition includes the 2 ms the request waited, unserved,
    // behind its own anchor snapshot, so it can exceed `token_fairness`.
    let tail_share = req
        .accounting
        .service
        .tokens
        .unwrap()
        .log_price(s.policy.token_fairness)
        .exp()
        * tail_rate;
    let (decode_rate, _) = s.service_rates(req);
    let decode_rate = decode_rate.unwrap();
    assert!(
        decode_rate > tail_rate,
        "decode feasible rate should exceed 2-token padded tail rate"
    );
    // lane_values must cap upward rate jumps before the first decode commit.
    let (values, _, scale) = s.lane_values(0);
    let unscaled_token_price = (values[handle.slot as usize].output_token
        - s.policy.output_token_value * (-scale).exp())
        * scale.exp();
    let normalized_share = unscaled_token_price * decode_rate;
    assert!(
        normalized_share <= tail_share + 1e-6,
        "lane_values decode transition must not inflate normalized token share: got {normalized_share}, limit {tail_share}"
    );

    // Committing the first decode step rebases upward in service_participants and clears prefill_rate.
    let decode_plan = s.plan().unwrap();
    assert_eq!(decode_plan.kind, GraphKind::Speculative);
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&decode_plan, fence).unwrap();
    assert!(s.request(handle).unwrap().accounting.service.prefill_rate.is_none());
    let (post_values, _, post_scale) = s.lane_values(0);
    let post_unscaled_price = (post_values[handle.slot as usize].output_token
        - s.policy.output_token_value * (-post_scale).exp())
        * post_scale.exp();
    let post_normalized_share = post_unscaled_price * decode_rate;
    // After the commit the price also carries the committed step's projected service. Service
    // over `T` ms raises a normalized price by at most `token_fairness * T / adaptation_ms`, the
    // unserved growth of `ServicePrice::observe`; an uncapped transition would instead multiply
    // the share by `decode_rate / tail_rate`.
    let step_ms = decode_plan.estimated_duration_ns() as f64 / 1e6;
    let limit = tail_share + s.policy.token_fairness * step_ms / s.policy.adaptation_ms;
    assert!(
        post_normalized_share <= limit + 1e-6,
        "service_participants decode transition must not inflate normalized token share: got {post_normalized_share}, limit {limit}"
    );
}

// ---------------------------------------------------------------------------------------------
// prefill token-rate normalizer versus padding dominance
// ---------------------------------------------------------------------------------------------

/// Scheduler under the throughput policy with one plain prefill graph per capacity in `caps`
/// (estimated at 6 ms plus 1 ms per 64 tokens of capacity) and speculative widths 1 and 8.
fn normalizer_engine(caps: &[usize]) -> RequestScheduler {
    let mut s = RequestScheduler::new(
        [13; 32],
        SchedulerLimits {
            max_active: 4,
            request_slots: 4,
            max_sequence_tokens: 65536,
            prefill_chunk_size: *caps.last().unwrap(),
            pages: 32768,
            snapshots: 256,
        },
        SchedulerCapabilities {
            completion_token_capacity: 16,
            vocabulary: 1 << 16,
            page_tokens: 64,
            vision: crate::model::VisionCapabilities::disabled(),
            extra_features_per_image: 0,
            draft_pages_per_request: 0,
            completion_inputs: vec![],
            async_grammar_graphs: vec![],
            speculative_allocations: vec![],
            state_rows_per_request: None,
            core_parameters: vec![],
        },
    )
    .unwrap();
    s.prefill_graphs(caps).unwrap();
    s.enable_speculation(&[1, 8]).unwrap();
    let mut graphs = super::tests::duration_graphs(4);
    graphs.retain(|g| g.kind != GraphKind::Prefill);
    for g in &mut graphs {
        g.estimated_duration_ns = match g.kind {
            GraphKind::Speculative => {
                5_500_000 + g.token_capacity as u64 * 225_000 + (g.batch_capacity as u64 - 1) * 350_000
            }
            GraphKind::Decode => 5_500_000,
            GraphKind::Snapshot => 2 * MS,
            _ => MS,
        };
    }
    for &capacity in caps {
        graphs.push(crate::execution::GraphDescriptor {
            grammar_delivery: false,
            output_bindings: vec![],
            tuned_bindings: vec![],
            confidence_width: 0,
            name: format!("prefill-{capacity}"),
            kind: GraphKind::Prefill,
            sampling_mode: SamplingMode::General,
            draft_tokens: 0,
            handle: 100 + capacity,
            batch_capacity: 1,
            token_capacity: capacity,
            packed_token_capacity: 0,
            prefill_capacity: 0,
            estimated_duration_ns: 6 * MS + capacity as u64 * MS / 64,
            input_bindings: vec![],
        });
    }
    s.measured_graph_durations(&graphs).unwrap();
    s.configure_policy(PolicyConfig::throughput()).unwrap();
    s
}

fn normalizer_spec(token: u32, prompt: usize, boundaries: &[usize], output: u32) -> RequestSpec {
    RequestSpec {
        prompt: vec![token; prompt],
        message_boundaries: boundaries.to_vec(),
        conditioning: vec![],
        max_new_tokens: output,
        grammar_constrained: false,
        prompt_logprobs: false,
        prefill_only: false,
        growable_output: true,
        preserve_message_anchor: !boundaries.is_empty(),
        cache_write_policy: Default::default(),
    }
}

/// Plans, commits, and completes one step. A prefill launch takes 6 ms plus 1 ms per 64 tokens
/// of work, except a 15,000-token launch on the 16384 graph, which takes 236.8 ms (1.5% less).
/// Every other graph takes its estimate, and every speculative lane accepts all of its drafts.
fn normalizer_step(s: &mut RequestScheduler) -> ScheduledPlan {
    let plan = s.plan().expect("a runnable step");
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&plan, fence).unwrap();
    let work: usize = plan.lanes.iter().map(|l| l.tokens).sum();
    let ns = if plan.kind != GraphKind::Prefill {
        plan.estimated_duration_ns().max(1)
    } else if plan.token_capacity == 16384 && work == 15_000 {
        236_800_000
    } else {
        6 * MS + work as u64 * MS / 64
    };
    s.advance_to(s.now_ns + ns).unwrap();
    let mut records = completion_records(s, &plan, fence, 7);
    if plan.kind == GraphKind::Speculative {
        for lane in &plan.lanes {
            if let Some(v) = records[lane.request.slot as usize].vector.as_mut() {
                v.offered_drafts = (lane.tokens as i64 - 1).max(0);
            }
        }
    }
    let output = s.complete(fence, &records, gpu_time(ns)).unwrap();
    for token in output {
        s.published_output(token.request, fence).unwrap();
    }
    finish_idle(s);
    plan
}

/// Admits a short prompt while one request decodes 20,000 tokens and steps until the prompt's
/// first output. Returns the milliseconds from admission to first output and the largest ratio,
/// over the steps where the prompt waits in prefill, of its `service_rates` token normalizer to
/// the best token rate among the prefill candidates that survive padding pruning.
///
/// With `large_graph`, the catalog also holds a 16384 graph that an earlier 31,384-token prompt
/// measured at fills 1.0 and 0.916 only. Its duration fit keeps no intercept, so it predicts a
/// few-token launch in tens of microseconds, while padding dominance never offers it for work
/// that fits a smaller graph.
fn short_prompt_behind_decoder(large_graph: bool, prompt: usize, boundaries: &[usize]) -> (f64, f64) {
    let caps: &[usize] = if large_graph { &[128, 2048, 16384] } else { &[128, 2048] };
    let mut s = normalizer_engine(caps);
    if large_graph {
        let warm = s.admit(normalizer_spec(1, 31_384, &[], 1)).unwrap();
        for _ in 0..1000 {
            if s.request(warm).is_err() {
                break;
            }
            normalizer_step(&mut s);
        }
        assert!(s.request(warm).is_err(), "the long prompt should finish");
    }
    let decoder = s.admit(normalizer_spec(3, 256, &[], 20_000)).unwrap();
    while s.request(decoder).unwrap().generated_tokens < 200 {
        normalizer_step(&mut s);
    }
    let short = s.admit(normalizer_spec(4, prompt, boundaries, 16)).unwrap();
    let arrived = s.now_ns;
    let mut worst_ratio = 0.0f64;
    loop {
        let r = s.request(short).unwrap();
        if r.phase == RequestPhase::Prefill && r.pending == 0 {
            if let Some(normalizer) = s.service_rates(r).0 {
                let (values, age, _) = s.lane_values(s.window_remaining().unwrap_or(0));
                let mut candidates = Vec::new();
                s.candidates(&mut candidates, &values, age);
                let kept = s.prune_padding(&mut candidates);
                let offered = candidates[..kept]
                    .iter()
                    .filter(|c| c.kind.is_prefill() && c.mask == 1u64 << short.slot)
                    .map(|c| {
                        let first_output = r.consumed_tokens as usize + c.work == r.prompt_tokens;
                        (c.work as f64 + f64::from(first_output)) / (c.duration_ns as f64 / 1e6)
                    })
                    .fold(0.0f64, f64::max);
                assert!(offered > 0.0, "a priced prefill should have an offered prefill candidate");
                worst_ratio = worst_ratio.max(normalizer / offered);
            }
        }
        normalizer_step(&mut s);
        if s.request(short).map_or(true, |r| r.generated_tokens > 0) {
            break;
        }
        assert!(s.request(decoder).is_ok(), "the short prompt got no output before the decoder ended");
    }
    ((s.now_ns - arrived) as f64 / 1e6, worst_ratio)
}

#[test]
fn prefill_normalizer_does_not_exceed_the_rate_of_an_offered_prefill_graph() {
    // A 2-token tail after an interior message anchor, a prompt one token past the smallest
    // graph, and a 143-token tail after an anchor.
    for (prompt, boundaries) in [(1483, &[700usize, 1481][..]), (129, &[][..]), (343, &[200][..])] {
        for large_graph in [false, true] {
            let (_, worst_ratio) = short_prompt_behind_decoder(large_graph, prompt, boundaries);
            assert!(
                worst_ratio > 0.0 && worst_ratio <= 1.0 + 1e-9,
                "prompt {prompt}, boundaries {boundaries:?}, large_graph {large_graph}: the normalizer is {worst_ratio}x the best offered prefill rate"
            );
        }
    }
}

#[test]
fn larger_unoffered_prefill_graph_does_not_delay_a_short_prompt_behind_a_decoder() {
    for (prompt, boundaries) in [(343, &[][..]), (343, &[200usize][..])] {
        let (without, _) = short_prompt_behind_decoder(false, prompt, boundaries);
        let (with, _) = short_prompt_behind_decoder(true, prompt, boundaries);
        assert!(
            with <= 2.0 * without,
            "prompt {prompt}, boundaries {boundaries:?}: first output after {with} ms with the 16384 graph registered, {without} ms without it"
        );
    }
}

/// Token-rate normalizer of a prompt whose next chunk is 16 tokens up to a message anchor, with
/// mixed shapes `(rows, decode width, prompt capacity)` registered. Each shape in `small` is
/// observed running that chunk in 8 ms. Shapes in `unmeasured` are registered without a duration
/// and never observed. `large`, when given, has prompt capacity 2048 and is observed only at
/// fill 1.0 (38 ms, position 0) and fill 0.916 (34.78 ms, position 8192), so its duration fit
/// predicts the 16-token chunk in 0.3 ms. Also asserts that padding dominance offers the prompt a
/// mixed candidate and does not offer `large`.
fn mixed_chunk_normalizer(
    small: &[(usize, usize, usize)],
    unmeasured: &[(usize, usize, usize)],
    large: Option<(usize, usize, usize)>,
) -> f64 {
    let shapes: Vec<_> = small
        .iter()
        .map(|&(b, w, p)| (b, w, p, 8 * MS))
        .chain(unmeasured.iter().map(|&(b, w, p)| (b, w, p, 0)))
        .chain(large.map(|(b, w, p)| (b, w, p, 38 * MS)))
        .collect();
    let mut s = mixed_engine(4, true, &shapes);
    let prompt = s
        .admit(RequestSpec {
            prompt: vec![1; 300],
            message_boundaries: vec![16],
            conditioning: vec![],
            max_new_tokens: 16,
            grammar_constrained: false,
            prompt_logprobs: false,
            prefill_only: false,
            growable_output: false,
            preserve_message_anchor: true,
            cache_write_policy: Default::default(),
        })
        .unwrap();
    initialize(&mut s, prompt);
    // Startup estimates are constant per graph; once they expire, observations fit each
    // shape's duration model.
    s.advance_to(s.now_ns + s.policy.estimate_ttl_ns + 1).unwrap();
    let mut observe = |(batch, width, capacity): (usize, usize, usize), start_position: u64, tokens: usize, ns: u64| {
        let observed = ScheduledStep {
            draft_tokens: 0,
            kind: GraphKind::Mixed,
            batch_capacity: batch,
            token_capacity: width,
            packed_token_capacity: 0,
            mixed: Some(MixedStep { prefill_capacity: capacity, prefill_row: Some(0), speculative: false }),
            lanes: vec![ScheduledLane { request: prompt, start_position, tokens }],
            requires_feedback: true,
        };
        s.costs.observe(&observed, gpu_time(ns));
    };
    for &shape in small {
        observe(shape, 0, 16, 8 * MS);
    }
    if let Some(shape) = large {
        observe(shape, 0, 2048, 38 * MS);
        observe(shape, 8192, 1876, 34_780_000);
    }
    for &(batch, width, capacity) in unmeasured {
        assert!(
            s.costs.mixed_entry(batch, width, capacity).flatten().is_none(),
            "mixed shape ({batch}, {width}, {capacity}) should have no duration estimate"
        );
    }
    let (values, age, _) = s.lane_values(s.window_remaining().unwrap_or(0));
    let mut candidates = Vec::new();
    s.candidates(&mut candidates, &values, age);
    let kept = s.prune_padding(&mut candidates);
    let offered: Vec<_> = candidates[..kept]
        .iter()
        .filter(|c| c.kind == GraphKind::Mixed && c.prefill_slot == Some(prompt.slot as usize))
        .map(|c| (c.batch, c.capacity, c.prefill_capacity))
        .collect();
    assert!(!offered.is_empty(), "the prompt should have an offered mixed candidate");
    if let Some(shape) = large {
        assert!(
            !offered.contains(&shape),
            "padding dominance should not offer mixed shape {shape:?}; offered {offered:?}"
        );
    }
    s.service_rates(s.request(prompt).unwrap()).0.unwrap()
}

/// Asserts that registering and observing `large` leaves the normalizer of the 16-token chunk
/// unchanged: `small` holds a measured shape that padding dominance prefers to `large`.
fn assert_mixed_normalizer_ignores(
    small: &[(usize, usize, usize)],
    unmeasured: &[(usize, usize, usize)],
    large: (usize, usize, usize),
) {
    let without = mixed_chunk_normalizer(small, unmeasured, None);
    let with = mixed_chunk_normalizer(small, unmeasured, Some(large));
    assert!(
        (with - without).abs() < 1e-9,
        "mixed shape {large:?} changed the 16-token prefill normalizer from {without} to {with} tok/ms"
    );
}

#[test]
fn mixed_prefill_normalizer_counts_the_smallest_measured_capacity_for_equal_work() {
    // Equal rows and decode width: the 128-token shape does the same work as the 2048 one.
    assert_mixed_normalizer_ignores(&[(2, 1, 128)], &[], (2, 1, 2048));
}

#[test]
fn mixed_prefill_normalizer_ignores_more_rows_behind_an_unmeasured_shape() {
    // Padding dominance removes both 4-row shapes for a request the 2-row shape can carry.
    // The unmeasured 4-row, 128-token shape must not let the 2048 one count.
    assert_mixed_normalizer_ignores(&[(2, 1, 128)], &[(4, 1, 128)], (4, 1, 2048));
}

#[test]
fn mixed_prefill_normalizer_ignores_more_rows_at_equal_width_and_capacity() {
    assert_mixed_normalizer_ignores(&[(2, 8, 2048)], &[], (4, 8, 2048));
}

#[test]
fn mixed_prefill_normalizer_ignores_a_wider_decode_shape_for_a_request_alone() {
    assert_mixed_normalizer_ignores(&[(2, 1, 128)], &[], (2, 8, 2048));
}

/// Token-rate normalizer of a 300-token prompt with a message anchor at `anchor`, and the mixed
/// shapes padding dominance offers it. Each entry of `observed` registers a mixed shape
/// `(rows, decode width, prompt capacity)` and observes it once, running the given number of
/// prompt tokens from position 0 in the given time.
fn mixed_normalizer_and_offers(
    anchor: usize,
    observed: &[((usize, usize, usize), usize, u64)],
) -> (f64, Vec<(usize, usize, usize)>) {
    let shapes: Vec<_> = observed.iter().map(|&((b, w, p), _, ns)| (b, w, p, ns)).collect();
    let mut s = mixed_engine(4, true, &shapes);
    let prompt = s
        .admit(RequestSpec {
            prompt: vec![1; 300],
            message_boundaries: vec![anchor],
            conditioning: vec![],
            max_new_tokens: 16,
            grammar_constrained: false,
            prompt_logprobs: false,
            prefill_only: false,
            growable_output: false,
            preserve_message_anchor: true,
            cache_write_policy: Default::default(),
        })
        .unwrap();
    initialize(&mut s, prompt);
    s.advance_to(s.now_ns + s.policy.estimate_ttl_ns + 1).unwrap();
    for &((batch, width, capacity), tokens, ns) in observed {
        let step = ScheduledStep {
            draft_tokens: 0,
            kind: GraphKind::Mixed,
            batch_capacity: batch,
            token_capacity: width,
            packed_token_capacity: 0,
            mixed: Some(MixedStep { prefill_capacity: capacity, prefill_row: Some(0), speculative: false }),
            lanes: vec![ScheduledLane { request: prompt, start_position: 0, tokens }],
            requires_feedback: true,
        };
        s.costs.observe(&step, gpu_time(ns));
    }
    let (values, age, _) = s.lane_values(s.window_remaining().unwrap_or(0));
    let mut candidates = Vec::new();
    s.candidates(&mut candidates, &values, age);
    let kept = s.prune_padding(&mut candidates);
    let offered = candidates[..kept]
        .iter()
        .filter(|c| c.kind == GraphKind::Mixed && c.prefill_slot == Some(prompt.slot as usize))
        .map(|c| (c.batch, c.capacity, c.prefill_capacity))
        .collect();
    (s.service_rates(s.request(prompt).unwrap()).0.unwrap(), offered)
}

/// Asserts that padding dominance offers the prompt both mixed shapes and that the normalizer is
/// the rate of `fast`, which sorts after `slow` in the order the normalizer reads shapes and is
/// the faster of the two.
fn assert_mixed_normalizer_counts_both(
    anchor: usize,
    slow: ((usize, usize, usize), usize, u64),
    fast: ((usize, usize, usize), usize, u64),
) {
    let (slow_alone, _) = mixed_normalizer_and_offers(anchor, &[slow]);
    let (fast_alone, _) = mixed_normalizer_and_offers(anchor, &[fast]);
    let (both, offered) = mixed_normalizer_and_offers(anchor, &[slow, fast]);
    assert!(
        offered.contains(&slow.0) && offered.contains(&fast.0),
        "padding dominance should offer {:?} and {:?}; offered {offered:?}",
        slow.0,
        fast.0
    );
    let expected = fast.1 as f64 / (fast.2 as f64 / 1e6);
    assert!(
        (fast_alone - expected).abs() < 1e-9 && slow_alone < fast_alone,
        "shape {:?} alone should set the normalizer to {expected} tok/ms above {slow_alone}: got {fast_alone}",
        fast.0
    );
    assert!(
        (both - fast_alone).abs() < 1e-9,
        "with {:?} also counted the normalizer should stay {fast_alone} tok/ms: got {both}",
        slow.0
    );
}

#[test]
fn mixed_prefill_normalizer_counts_shapes_neither_of_which_dominates() {
    // Two rows with decode width 8 against four rows with decode width 1: neither has at most
    // the other's rows and decode width, so the planner offers both for the 16-token chunk.
    assert_mixed_normalizer_counts_both(16, ((2, 8, 128), 16, 8 * MS), ((4, 1, 2048), 16, MS));
}

#[test]
fn mixed_prefill_normalizer_counts_a_larger_capacity_that_does_more_work() {
    // Equal rows and decode width, but the 128-token shape carries 128 tokens toward the
    // anchor at 200 and the 2048-token shape carries all 200.
    assert_mixed_normalizer_counts_both(200, ((2, 1, 128), 128, 8 * MS), ((2, 1, 2048), 200, 2 * MS));
}

#[test]
fn gpu_confidence_calibration_corrects_overconfident_forecasts_for_binary_and_survival_paths() {
    for use_survival in [false, true] {
        let mut scheduler = joined_round_engine(crate::execution::PrefixAllocation::Gpu);
        let handle = add(&mut scheduler, 1, 64, 512);
        ready(&mut scheduler, &[handle]);
        let slots = scheduler.limits.request_capacity();
        // GPU confidence claims 0.95 per draft step, while realized survival drops sharply after depth 0.
        for _ in 0..32 {
            let plan = scheduler.plan().unwrap();
            let fence = Fence(scheduler.submitted.0 + 1);
            scheduler.commit(&plan, fence).unwrap();
            let mut records = completion_records(&scheduler, &plan, fence, 1);
            let offered = plan.lanes[0].tokens.saturating_sub(1).min(4);
            records[handle.slot as usize].vector.as_mut().unwrap().offered_drafts = offered as i64;
            let confidence = vec![vec![0.95; 15]; plan.batch_capacity];
            if use_survival {
                let mut surv = vec![vec![-1.0f32; 15]; slots];
                for d in 0..offered {
                    surv[handle.slot as usize][d] = if d == 0 { 0.92 } else { 0.08 };
                }
                scheduler
                    .complete_packed_round_with_survival(fence, &records, gpu_time(MS), &confidence, Some(&surv))
                    .unwrap();
            } else {
                scheduler
                    .complete_packed_round(fence, &records, gpu_time(MS), &confidence)
                    .unwrap();
            }
        }
        let request = scheduler.request(handle).unwrap();
        let curve = scheduler.speculative_curve(request, false);
        assert!(curve[0] > 0.8, "use_survival={use_survival}: depth 0 should stay high, got {:?}", &curve[..4]);
        assert!(curve[1] < 0.25, "use_survival={use_survival}: depth 1 should calibrate down, got {:?}", &curve[..4]);
        assert!(curve[2] <= curve[1], "calibrated curve must stay nonincreasing, got {:?}", &curve[..4]);
    }
}

#[test]
fn gpu_confidence_calibration_keeps_calibrated_drafter_near_unity() {
    let mut scheduler = joined_round_engine(crate::execution::PrefixAllocation::Gpu);
    let handle = add(&mut scheduler, 1, 64, 512);
    ready(&mut scheduler, &[handle]);
    let slots = scheduler.limits.request_capacity();
    let per_step = 0.8f32;
    for _ in 0..32 {
        let plan = scheduler.plan().unwrap();
        let fence = Fence(scheduler.submitted.0 + 1);
        scheduler.commit(&plan, fence).unwrap();
        let mut records = completion_records(&scheduler, &plan, fence, 1);
        let offered = plan.lanes[0].tokens.saturating_sub(1).min(4);
        records[handle.slot as usize].vector.as_mut().unwrap().offered_drafts = offered as i64;
        let mut surv = vec![vec![-1.0f32; 15]; slots];
        let mut prefix = 1.0f32;
        for d in 0..offered {
            prefix *= per_step;
            surv[handle.slot as usize][d] = prefix;
        }
        scheduler
            .complete_packed_round_with_survival(
                fence, &records, gpu_time(MS), &vec![vec![per_step; 15]; plan.batch_capacity], Some(&surv),
            )
            .unwrap();
    }
    for d in 0..4 {
        let f = scheduler.forecasts.calibration_factor(d);
        assert!((f - 1.0).abs() < 0.03, "calibrated drafter factor at depth {d} drifted: {f}");
    }
}

#[test]
fn gpu_confidence_calibration_isolates_two_lane_observations() {
    let mut scheduler = joined_round_engine(crate::execution::PrefixAllocation::Gpu);
    let a = add(&mut scheduler, 1, 64, 512);
    let b = add(&mut scheduler, 2, 64, 512);
    ready(&mut scheduler, &[a, b]);
    let slots = scheduler.limits.request_capacity();
    for _ in 0..24 {
        let plan = scheduler.plan().unwrap();
        let fence = Fence(scheduler.submitted.0 + 1);
        scheduler.commit(&plan, fence).unwrap();
        let mut records = completion_records(&scheduler, &plan, fence, 1);
        let mut surv = vec![vec![-1.0f32; 15]; slots];
        let mut confidence = vec![vec![0.8f32; 15]; plan.batch_capacity];
        let mut remaining = plan.packed_token_capacity.saturating_sub(plan.lanes.len());
        for (row, lane) in plan.lanes.iter().enumerate() {
            let max_off = lane.tokens.saturating_sub(1).min(remaining);
            let offered = if row == 0 { max_off.min(2) } else { max_off.min(1) };
            remaining = remaining.saturating_sub(offered);
            let emitted = (offered.min(1) + 1) as i64;
            {
                let vec = records[lane.request.slot as usize].vector.as_mut().unwrap();
                vec.offered_drafts = offered as i64;
                vec.accepted_drafts = offered.min(1) as i64;
                vec.emitted_count = emitted;
            }
            records[lane.request.slot as usize].generated_tokens =
                scheduler.request(lane.request).unwrap().generated_tokens as i64 + emitted;
            records[lane.request.slot as usize].consumed_tokens =
                scheduler.request(lane.request).unwrap().consumed_tokens as i64 + emitted;
            confidence[row] = vec![if row == 0 { 0.9 } else { 0.5 }; 15];
            for d in 0..offered {
                surv[lane.request.slot as usize][d] = if d == 0 {
                    if row == 0 { 0.9 } else { 0.5 }
                } else {
                    0.1
                };
            }
        }
        scheduler
            .complete_packed_round_with_survival(fence, &records, gpu_time(MS), &confidence, Some(&surv))
            .unwrap();
    }
    // Depth 0 matched predictions on both lanes (~1.0); depth 1 was only offered on lane 0 with 0.1 vs 0.81.
    assert!((scheduler.forecasts.calibration_factor(0) - 1.0).abs() < 0.05);
    assert!(scheduler.forecasts.calibration_factor(1) < 0.35);
}

#[test]
fn gpu_confidence_per_step_calibration_recovers_underconfident_and_unobserved_depths() {
    // Case 1: Underconfident per-step proxy (e.g. Simpson index 0.45 vs true conditional 0.80).
    // Cumulative ratio at depth 4 is (0.80/0.45)^5 = 17.8, which a cumulative 2x clamp would crush.
    let mut scheduler = joined_round_engine(crate::execution::PrefixAllocation::Gpu);
    let handle = add(&mut scheduler, 1, 64, 1024);
    ready(&mut scheduler, &[handle]);
    let slots = scheduler.limits.request_capacity();
    for _ in 0..32 {
        let plan = scheduler.plan().unwrap();
        let fence = Fence(scheduler.submitted.0 + 1);
        scheduler.commit(&plan, fence).unwrap();
        let mut records = completion_records(&scheduler, &plan, fence, 1);
        let offered = plan.lanes[0].tokens.saturating_sub(1).min(plan.packed_token_capacity.saturating_sub(1));
        records[handle.slot as usize].vector.as_mut().unwrap().offered_drafts = offered as i64;
        let confidence = vec![vec![0.45f32; 15]; plan.batch_capacity];
        let mut surv = vec![vec![-1.0f32; 15]; slots];
        let mut prefix = 1.0f32;
        for d in 0..offered {
            prefix *= 0.80;
            surv[handle.slot as usize][d] = prefix;
        }
        scheduler
            .complete_packed_round_with_survival(fence, &records, gpu_time(MS), &confidence, Some(&surv))
            .unwrap();
    }
    let curve = scheduler.speculative_curve(scheduler.request(handle).unwrap(), false);
    assert!(curve[0] > 0.72, "depth 0 should calibrate up to ~0.80, got {:?}", &curve[..5]);
    assert!(curve[3] > 0.32, "depth 3 should calibrate up to ~0.41 without cumulative clamp collapse, got {:?}", &curve[..5]);

    // Case 2: Overconfident drafter verified only through depth 1 (offered=2). Unobserved deeper
    // steps inherit the deepest verified per-step factor instead of defaulting to unity.
    let mut shallow = joined_round_engine(crate::execution::PrefixAllocation::Gpu);
    let req = add(&mut shallow, 1, 64, 1024);
    ready(&mut shallow, &[req]);
    for _ in 0..32 {
        let plan = shallow.plan().unwrap();
        let fence = Fence(shallow.submitted.0 + 1);
        shallow.commit(&plan, fence).unwrap();
        let mut records = completion_records(&shallow, &plan, fence, 1);
        let offered = plan.lanes[0].tokens.saturating_sub(1).min(2);
        records[req.slot as usize].vector.as_mut().unwrap().offered_drafts = offered as i64;
        let confidence = vec![vec![0.85f32; 15]; plan.batch_capacity];
        let mut surv = vec![vec![-1.0f32; 15]; slots];
        let mut prefix = 1.0f32;
        for d in 0..offered {
            prefix *= 0.55;
            surv[req.slot as usize][d] = prefix;
        }
        shallow
            .complete_packed_round_with_survival(fence, &records, gpu_time(MS), &confidence, Some(&surv))
            .unwrap();
    }
    let shallow_curve = shallow.speculative_curve(shallow.request(req).unwrap(), false);
    assert!(shallow_curve[1] < 0.36, "verified depth 1 should be ~0.30, got {:?}", &shallow_curve[..5]);
    assert!(shallow_curve[2] < 0.22, "unobserved depth 2 must inherit per-step calibration (~0.17), got {:?}", &shallow_curve[..5]);
    assert!(shallow_curve[3] < 0.14, "unobserved depth 3 must inherit per-step calibration (~0.09), got {:?}", &shallow_curve[..5]);
}

#[test]
fn gpu_allocation_surplus_invariants_and_within_request_variance() {
    // 1. Pure between-request heterogeneity (zero step-to-step variance): actual == forecast => factor == 1.0.
    let mut forecasts = rounds::Forecasts::new(8);
    let easy = vec![0.95f32, 0.90, 0.85, 0.80, 0.72, 0.65, 0.58];
    let hard = vec![0.35f32, 0.10, 0.02, 0.0, 0.0, 0.0, 0.0];
    for i in 0..32 {
        let curve = if i % 2 == 0 { easy.clone() } else { hard.clone() };
        forecasts.observe_surplus(curve.clone(), curve);
    }
    let table = forecasts.surplus_table(7).unwrap();
    for lanes in [1, 2, 8, 16, 32] {
        for budget in [0, lanes, 2 * lanes, 4 * lanes, 7 * lanes] {
            let f = table.factor(lanes, budget, 1.0);
            assert!((f - 1.0).abs() < 1e-9, "heterogeneity-only must stay 1.0 (lanes={lanes} budget={budget}): {f}");
        }
    }

    // 2. Pure level shift (constant multiple, zero variance): factor == 1.0 everywhere.
    let mut shifted = rounds::Forecasts::new(8);
    for _ in 0..16 {
        shifted.observe_surplus(
            vec![0.80, 0.60, 0.40, 0.24, 0.12, 0.06, 0.02],
            vec![0.40, 0.30, 0.20, 0.12, 0.06, 0.03, 0.01],
        );
    }
    let shifted_table = shifted.surplus_table(7).unwrap();
    assert!((shifted_table.factor(16, 32, 1.0) - 1.0).abs() < 1e-9);

    // 3. Real within-request step-to-step burstiness: easy & hard steps share the same time-averaged forecast.
    let mut bursty = rounds::Forecasts::new(8);
    let mean: Vec<f32> = easy.iter().zip(&hard).map(|(a, b)| 0.5 * (a + b)).collect();
    for i in 0..64 {
        let actual = if i % 2 == 0 { easy.clone() } else { hard.clone() };
        bursty.observe_surplus(actual, mean.clone());
    }
    let bursty_table = bursty.surplus_table(7).unwrap();
    assert_eq!(bursty_table.factor(1, 2, 1.0), 1.0, "single lane has no cross-lane cherry-picking");
    assert_eq!(bursty_table.factor(16, 16 * 7, 1.0), 1.0, "uncrowded shape has no cherry-picking surplus");
    let packed_f = bursty_table.factor(16, 32, 1.0);
    assert!(packed_f > 1.25 && packed_f < 1.60, "expected strong positive surplus at B=16, r=2, got {packed_f}");
    let alpha06_f = bursty_table.factor(16, 32, 0.6);
    assert!(alpha06_f > 1.0 && alpha06_f < packed_f, "smaller alpha should naturally reduce surplus: {alpha06_f} vs {packed_f}");
}

#[test]
fn gpu_allocation_surplus_rescues_packed_speculative_at_alpha_one_and_falls_back_when_broken() {
    let mut scheduler = engine(16, true);
    throughput_only(&mut scheduler);
    let mut graphs = super::tests::duration_graphs(16);
    for g in &mut graphs {
        g.estimated_duration_ns = match (g.kind, g.batch_capacity, g.token_capacity) {
            (GraphKind::Init | GraphKind::Prefill, _, _) => MS,
            (GraphKind::Speculative, 16, 1) => 10 * MS,
            _ => 50 * MS,
        };
    }
    // Add a packed B=16, D=7, W=8, P=48 GPU-allocated graph (22 ms) competing against B=16, W=1 (10 ms).
    graphs.push(crate::execution::GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
        name: "packed-16x8-p48".into(),
        kind: GraphKind::Speculative,
        sampling_mode: SamplingMode::General,
        handle: graphs.len() + 1,
        batch_capacity: 16,
        draft_tokens: 7,
        token_capacity: 8,
        packed_token_capacity: 48,
        prefill_capacity: 0,
        estimated_duration_ns: 22 * MS,
        confidence_width: 7,
        tuned_bindings: vec![],
        input_bindings: vec![],
    });
    scheduler.measured_graph_durations(&graphs).unwrap();
    scheduler.capabilities.speculative_allocations =
        vec![(16, 7, 8, 48, crate::execution::PrefixAllocation::Gpu)];
    let handles: Vec<_> = (0..16).map(|i| add(&mut scheduler, i + 1, 64, 512)).collect();
    ready(&mut scheduler, &handles);

    // Mean curve [0.60, 0.47, 0.425, ...]:
    //   without surplus: 16 + 16*(0.60+0.47) = 33.12 tok / 22ms = 1.505 tok/ms < B16xW1 (16 / 10ms = 1.60 tok/ms)
    //   with bursty step-to-step variance (surplus ~1.49x): 16 + 17.12*1.49 = 41.5 tok / 22ms = 1.89 > 1.60
    let easy = vec![0.95f32, 0.90, 0.85, 0.78, 0.70, 0.60, 0.50];
    let hard = vec![0.25f32, 0.04, 0.0, 0.0, 0.0, 0.0, 0.0];
    let mean: Vec<f32> = easy.iter().zip(&hard).map(|(a, b)| 0.5 * (a + b)).collect();
    scheduler.forecasts.population = mean.clone();
    let without_surplus = scheduler.plan().unwrap();
    assert_eq!((without_surplus.batch_capacity, without_surplus.token_capacity), (16, 1),
        "without variance surplus, mean-only pricing should underprice P=48 below B16xW1");
    for i in 0..64 {
        let actual = if i % 2 == 0 { easy.clone() } else { hard.clone() };
        scheduler.forecasts.observe_surplus(actual, mean.clone());
    }
    let plan = scheduler.plan().unwrap();
    assert_eq!((plan.batch_capacity, plan.token_capacity, plan.packed_token_capacity), (16, 8, 48),
        "order-statistic surplus should select packed B16xW8 P=48 at alpha=1.0");

    // Now simulate a broken drafter (realized survival ~0 despite high predicted confidence):
    // calibration pulls expected drafts near 0, so scheduler must cleanly fall back to W=1.
    for _ in 0..64 {
        for d in 0..7 {
            scheduler.forecasts.observe_calibration(d, 0.0, f64::from(mean[d]));
        }
    }
    let fallback = scheduler.plan().unwrap();
    assert_eq!((fallback.batch_capacity, fallback.token_capacity), (16, 1),
        "broken drafter must fall back cleanly to B16xW1 even with positive surplus history");
}

#[test]
fn gpu_confidence_calibration_is_per_request_and_resists_cross_workload_bleed() {
    let mut scheduler = joined_round_engine(crate::execution::PrefixAllocation::Gpu);
    let slots = scheduler.limits.request_capacity();

    // Simulate a preceding C=32 hard/overconfident workload that depresses global calibration to ~0.50.
    for _ in 0..64 {
        for d in 0..4 {
            scheduler.forecasts.observe_calibration(d, 0.40, 0.80);
        }
    }
    for d in 0..4 {
        assert!(scheduler.forecasts.calibration_factor(d) < 0.55,
            "precondition: global depth {d} should be depressed");
    }

    // Launch two concurrent fresh requests: A is well-calibrated (true f=1.0), B is overconfident (true f=0.5).
    let a = add(&mut scheduler, 1, 64, 1024);
    let b = add(&mut scheduler, 2, 64, 1024);
    ready(&mut scheduler, &[a, b]);

    // Before observing any rounds, fresh requests inherit the global prior (preserving instant broken-drafter safety).
    assert!((scheduler.forecasts.request_calibration_factor(a, 0) - scheduler.forecasts.calibration_factor(0)).abs() < 1e-9);
    assert!((scheduler.forecasts.request_calibration_factor(b, 0) - scheduler.forecasts.calibration_factor(0)).abs() < 1e-9);

    let step_pair = |scheduler: &mut RequestScheduler, max_depth: usize| {
        let plan = scheduler.plan().unwrap();
        let fence = Fence(scheduler.submitted.0 + 1);
        scheduler.commit(&plan, fence).unwrap();
        let mut records = completion_records(scheduler, &plan, fence, 1);
        let mut surv = vec![vec![-1.0f32; 15]; slots];
        let mut confidence = vec![vec![0.85f32; 15]; plan.batch_capacity];
        let mut remaining = plan.packed_token_capacity.saturating_sub(plan.lanes.len());
        for (row, lane) in plan.lanes.iter().enumerate() {
            let offered = lane.tokens.saturating_sub(1).min(max_depth).min(remaining);
            remaining = remaining.saturating_sub(offered);
            let emitted = (offered + 1) as i64;
            {
                let rec = &mut records[lane.request.slot as usize];
                let vec = rec.vector.as_mut().unwrap();
                vec.verification_width = lane.tokens as i64;
                vec.offered_drafts = offered as i64;
                vec.accepted_drafts = offered as i64;
                vec.emitted_count = emitted;
                for idx in 0..emitted as usize {
                    vec.tokens[idx] = 1;
                }
                for idx in emitted as usize..vec.tokens.len() {
                    vec.tokens[idx] = -1;
                }
                rec.token_id = 1;
            }
            records[lane.request.slot as usize].generated_tokens =
                scheduler.request(lane.request).unwrap().generated_tokens as i64 + emitted;
            records[lane.request.slot as usize].consumed_tokens =
                scheduler.request(lane.request).unwrap().consumed_tokens as i64 + emitted;
            confidence[row] = vec![0.85f32; 15];
            let true_scale = if lane.request == a { 1.0f32 } else { 0.5f32 };
            let mut prefix = 1.0f32;
            for d in 0..offered {
                prefix *= 0.85;
                surv[lane.request.slot as usize][d] = prefix * true_scale;
            }
        }
        scheduler
            .complete_packed_round_with_survival(fence, &records, gpu_time(MS), &confidence, Some(&surv))
            .unwrap();
    };

    // Run 20 rounds offering at most depths 0..2 (censoring depth 2).
    for _ in 0..20 {
        step_pair(&mut scheduler, 2);
    }

    // Lane A must escape the depressed global prior AND remain isolated from concurrent overconfident Lane B.
    let a_f0 = scheduler.forecasts.request_calibration_factor(a, 0);
    let b_f0 = scheduler.forecasts.request_calibration_factor(b, 0);
    assert!(a_f0 > 0.90, "well-calibrated lane A should recover near 1.0, got {a_f0}");
    assert!(b_f0 < 0.58, "overconfident lane B should stay near 0.5, got {b_f0}");
    assert!(a_f0 - b_f0 > 0.35, "per-request calibration must isolate heterogeneous lanes: a={a_f0} b={b_f0}");

    // Advance Lane A past 256+ generated tokens while keeping depth 2 censored, then deliver ONE probe at depth 2.
    // Because Lane A's unobserved prior at depth 2 ages with a 128-token half-life, one probe escapes the
    // depressed global prior (>0.78) instead of crawling by 1/32 (~+0.015).
    for _ in 0..90 {
        step_pair(&mut scheduler, 2);
    }
    let before_probe = scheduler.forecasts.request_calibration_factor(a, 2);
    assert!(before_probe < 0.55, "depth 2 was never offered yet, should still reflect prior: {before_probe}");
    step_pair(&mut scheduler, 3);
    let after_probe = scheduler.forecasts.request_calibration_factor(a, 2);
    assert!(after_probe > 0.78, "single probe after aging should rapidly escape censoring trap, got {after_probe}");
}

#[test]
fn gpu_allocation_surplus_supports_width_two_depth_one_and_falls_back_conservatively() {
    // 1. Pure between-request heterogeneity at depth=1 (width=2): factor == 1.0 identically.
    let mut hetero = rounds::Forecasts::new(8);
    for i in 0..32 {
        let v = if i % 2 == 0 { vec![0.95f32] } else { vec![0.25f32] };
        hetero.observe_surplus(v.clone(), v);
    }
    let hetero_table = hetero.surplus_table(1).unwrap();
    assert!((hetero_table.factor(32, 16, 1.0) - 1.0).abs() < 1e-9);

    // 2. Within-request step-to-step burstiness at depth=1 (e.g. crowded B=32, W=2, P=48):
    //    realizes strong surplus at quota=0.5, returns 1.0 at uncrowded quota=1.0 or single lane.
    let mut bursty = rounds::Forecasts::new(8);
    for i in 0..64 {
        let actual = if i % 2 == 0 { vec![0.95f32] } else { vec![0.25f32] };
        bursty.observe_surplus(actual, vec![0.60f32]);
    }
    let table_d1 = bursty.surplus_table(1).unwrap();
    assert_eq!(table_d1.factor(1, 1, 1.0), 1.0);
    assert_eq!(table_d1.factor(32, 32, 1.0), 1.0, "uncrowded B=32xW=2 P=64 has zero surplus");
    let f_w2 = table_d1.factor(32, 16, 1.0);
    assert!(f_w2 > 1.45 && f_w2 < 1.65, "crowded B=32xW=2 P=48 should capture depth-1 Lorenz surplus, got {f_w2}");
    let f_w2_a06 = table_d1.factor(32, 16, 0.6);
    assert!(f_w2_a06 > 1.0 && f_w2_a06 < f_w2);

    // 3. Conservative fallback: when only depth-1 history exists, surplus_table(7) falls back to eff_depth=1
    //    (still pricing quota < 1.0 accurately, and returning 1.0 without extrapolating for quota >= 1.0).
    let fallback_d7 = bursty.surplus_table(7).unwrap();
    assert!((fallback_d7.factor(32, 16, 1.0) - f_w2).abs() < 1e-9);
    assert_eq!(fallback_d7.factor(32, 32, 1.0), 1.0, "must not extrapolate beyond observed eff_depth=1");

    // 4. End-to-end: crowded B=16, D=1, W=2, P=24 (draft_budget=8) beats B=16, W=1 once depth-1 surplus
    //    is populated by completed W=2 rounds.
    let mut scheduler = engine(16, true);
    throughput_only(&mut scheduler);
    let mut graphs = super::tests::duration_graphs(16);
    for g in &mut graphs {
        g.estimated_duration_ns = match (g.kind, g.batch_capacity, g.token_capacity) {
            (GraphKind::Init | GraphKind::Prefill, _, _) => MS,
            (GraphKind::Speculative, 16, 1) => 10 * MS,
            _ => 50 * MS,
        };
    }
    graphs.push(crate::execution::GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
        name: "packed-16x2-p24".into(),
        kind: GraphKind::Speculative,
        sampling_mode: SamplingMode::General,
        handle: graphs.len() + 1,
        batch_capacity: 16,
        draft_tokens: 1,
        token_capacity: 2,
        packed_token_capacity: 24,
        prefill_capacity: 0,
        estimated_duration_ns: 135 * MS / 10, // 13.5 ms
        confidence_width: 1,
        tuned_bindings: vec![],
        input_bindings: vec![],
    });
    scheduler.measured_graph_durations(&graphs).unwrap();
    scheduler.capabilities.speculative_allocations =
        vec![(16, 1, 2, 24, crate::execution::PrefixAllocation::Gpu)];
    let handles: Vec<_> = (0..16).map(|i| add(&mut scheduler, i + 1, 64, 512)).collect();
    ready(&mut scheduler, &handles);
    scheduler.forecasts.population = vec![0.60, 0.30, 0.15, 0.08, 0.04, 0.02, 0.01];
    // Without surplus: 16 + 8*0.60 = 20.8 / 13.5ms = 1.54 tok/ms < B16xW1 (16 / 10ms = 1.60 tok/ms).
    let before = scheduler.plan().unwrap();
    assert_eq!((before.batch_capacity, before.token_capacity), (16, 1));
    // With depth-1 surplus (~1.55x): 16 + 4.8*1.55 = 23.44 / 13.5ms = 1.74 > 1.60.
    for i in 0..32 {
        let actual = if i % 2 == 0 { vec![0.95f32] } else { vec![0.25f32] };
        scheduler.forecasts.observe_surplus(actual, vec![0.60f32]);
    }
    let after = scheduler.plan().unwrap();
    assert_eq!((after.batch_capacity, after.token_capacity, after.packed_token_capacity), (16, 2, 24),
        "depth-1 surplus should rescue crowded B=16xW=2 P=24 at alpha=1.0");

    // Completing a W=2 (depth_limit=1) round must also push entries into the depth-1 surplus ring
    // without touching the deeper surplus ring.
    let before_d1 = scheduler.forecasts.surplus_depth_one_entries();
    let before_deep = scheduler.forecasts.surplus_deep_entries();
    let fence = Fence(scheduler.submitted.0 + 1);
    scheduler.commit(&after, fence).unwrap();
    let mut records = completion_records(&scheduler, &after, fence, 0);
    let mut remaining = after.packed_token_capacity.saturating_sub(after.lanes.len());
    for lane in &after.lanes {
        let offered = lane.tokens.saturating_sub(1).min(remaining);
        remaining = remaining.saturating_sub(offered);
        let vec = records[lane.request.slot as usize].vector.as_mut().unwrap();
        vec.verification_width = lane.tokens as i64;
        vec.offered_drafts = offered as i64;
    }
    let width = scheduler.capabilities.completion_token_capacity - 1;
    let confidence = vec![vec![0.8f32; width]; after.batch_capacity];
    scheduler.complete_packed_round(fence, &records, gpu_time(135 * MS / 10), &confidence).unwrap();
    assert_eq!(scheduler.forecasts.surplus_depth_one_entries(), before_d1 + 16,
        "completed W=2 packed round should feed depth-1 surplus ring");
    assert_eq!(scheduler.forecasts.surplus_deep_entries(), before_deep,
        "completed W=2 packed round must not evict or pollute deep surplus ring");
}

#[test]
fn gpu_surplus_history_retains_256_lane_steps_and_isolates_depth_one_from_deep_ring() {
    let mut forecasts = rounds::Forecasts::new(8);
    let easy = vec![0.95f32, 0.90, 0.85, 0.78];
    let hard = vec![0.25f32, 0.04, 0.0, 0.0];
    let mean: Vec<f32> = easy.iter().zip(&hard).map(|(a, b)| 0.5 * (a + b)).collect();
    for i in 0..256 {
        let actual = if i % 2 == 0 { easy.clone() } else { hard.clone() };
        forecasts.observe_surplus(actual, mean.clone());
    }
    assert_eq!(forecasts.surplus_deep_entries(), 256, "deep ring should retain 8 full C=32 rounds");
    assert_eq!(forecasts.surplus_depth_one_entries(), 256, "depth-1 ring should retain 8 full C=32 rounds");

    // 512 consecutive W=2 (depth=1) lane-steps must keep depth-1 fresh WITHOUT evicting deep curves,
    // so querying depth=7 still falls back to observed depth=4 rather than starving deeper shapes.
    for i in 0..512 {
        let a0 = if i % 2 == 0 { 0.95f32 } else { 0.25f32 };
        forecasts.observe_surplus(vec![a0], vec![0.60f32]);
    }
    assert_eq!(forecasts.surplus_deep_entries(), 256, "W=2 traffic must not evict deeper curves");
    assert_eq!(forecasts.surplus_depth_one_entries(), 256, "depth-1 ring should cap cleanly at 256 entries");

    let table_d7 = forecasts.surplus_table(7).expect("should fall back to observed depth 4");
    let packed_f = table_d7.factor(16, 31, 1.0);
    assert!(packed_f > 1.20 && packed_f < 1.60, "expected positive surplus at B=16, budget=31, got {packed_f}");
    assert_eq!(table_d7.factor(16, 64, 1.0), 1.0, "uncrowded relative to observed depth 4 must stay 1.0");
    assert_eq!(table_d7.factor(1, 2, 1.0), 1.0);
}

#[test]
fn large_batch_single_low_acceptance_round_does_not_collapse_calibration() {
    let mut scheduler = engine(32, true);
    throughput_only(&mut scheduler);
    let mut graphs = super::tests::duration_graphs(32);
    for g in &mut graphs {
        g.estimated_duration_ns = match (g.kind, g.batch_capacity, g.token_capacity) {
            (GraphKind::Init | GraphKind::Prefill, _, _) => MS,
            (GraphKind::Speculative, 32, 1) => 9 * MS,
            (GraphKind::Speculative, 32, 2) => 12 * MS,
            _ => 50 * MS,
        };
    }
    scheduler.measured_graph_durations(&graphs).unwrap();
    scheduler.capabilities.speculative_allocations =
        vec![(32, 1, 2, 64, crate::execution::PrefixAllocation::Gpu)];
    let handles: Vec<_> = (0..32).map(|i| add(&mut scheduler, i + 1, 64, 512)).collect();
    ready(&mut scheduler, &handles);
    let slots = scheduler.limits.request_capacity();

    // Establish 16 well-calibrated B=32 W=2 rounds (predicted=0.70, realized=0.68).
    for _ in 0..16 {
        let plan = scheduler.plan().unwrap();
        assert_eq!((plan.batch_capacity, plan.token_capacity), (32, 2));
        let fence = Fence(scheduler.submitted.0 + 1);
        scheduler.commit(&plan, fence).unwrap();
        let mut records = completion_records(&scheduler, &plan, fence, 1);
        let mut surv = vec![vec![-1.0f32; 15]; slots];
        let confidence = vec![vec![0.70; 15]; plan.batch_capacity];
        for lane in &plan.lanes {
            records[lane.request.slot as usize].vector.as_mut().unwrap().offered_drafts = 1;
            surv[lane.request.slot as usize][0] = 0.68;
        }
        scheduler
            .complete_packed_round_with_survival(fence, &records, gpu_time(12 * MS), &confidence, Some(&surv))
            .unwrap();
    }

    // One correlated low-acceptance B=32 round (all 32 lanes drop to realized=0.05).
    let plan = scheduler.plan().unwrap();
    let fence = Fence(scheduler.submitted.0 + 1);
    scheduler.commit(&plan, fence).unwrap();
    let mut records = completion_records(&scheduler, &plan, fence, 1);
    let mut surv = vec![vec![-1.0f32; 15]; slots];
    let confidence = vec![vec![0.70; 15]; plan.batch_capacity];
    for lane in &plan.lanes {
        records[lane.request.slot as usize].vector.as_mut().unwrap().offered_drafts = 1;
        surv[lane.request.slot as usize][0] = 0.05;
    }
    scheduler
        .complete_packed_round_with_survival(fence, &records, gpu_time(12 * MS), &confidence, Some(&surv))
        .unwrap();

    // Both the once-per-round population prior and every lane's calibrated forecast must stay
    // above the W=2 vs W=1 threshold (32*1.60/12ms > 32/9ms) instead of collapsing into W=1.
    assert!(scheduler.forecasts.calibration_factor(0) > 0.85,
        "single correlated B=32 round must not collapse population prior: {}",
        scheduler.forecasts.calibration_factor(0));
    let next = scheduler.plan().unwrap();
    assert_eq!((next.batch_capacity, next.token_capacity), (32, 2),
        "single correlated B=32 dip must not trap scheduler in W=1");
}

const DEEPSEEK_16K_PREFILL_CATALOG: [usize; 11] = [
    256, 512, 1024, 2048, 4096, 6144, 8192, 10240, 12288, 14336, 16384,
];

fn realistic_sm120_duration_ns(kind: GraphKind, capacity: usize) -> u64 {
    match kind {
        GraphKind::Prefill => 15_000_000 + (capacity as u64 * 230_000_000) / 16_384,
        GraphKind::TerminalPrefill => 18_000_000 + (capacity as u64 * 230_000_000) / 16_384,
        GraphKind::ScoredPrefill => 20_000_000 + (capacity as u64 * 230_000_000) / 16_384,
        GraphKind::Init | GraphKind::Restore => 150_000,
        GraphKind::Snapshot => 500_000,
        GraphKind::Decode | GraphKind::Resume => 12_000_000,
        _ => 1_000_000,
    }
}

fn cold_deepseek_16k_engine(with_terminal: bool) -> RequestScheduler {
    prefill_catalog_engine(
        SchedulerLimits {
            max_active: 1,
            request_slots: 1,
            max_sequence_tokens: 131_072,
            prefill_chunk_size: 16_384,
            pages: 4096,
            snapshots: 32,
        },
        &DEEPSEEK_16K_PREFILL_CATALOG,
        if with_terminal { &DEEPSEEK_16K_PREFILL_CATALOG } else { &[] },
        false,
        |_| 0,
        |_| 0,
    )
}

#[derive(Debug)]
struct PrefillRunMetrics {
    launches: usize,
    prefill_discoveries: usize,
    total_discoveries: usize,
    init_origin: PlanOrigin,
    prefill_ns: u64,
    sequence: Vec<(GraphKind, usize, usize, PlanOrigin)>,
}

fn run_cold_request_metrics(
    s: &mut RequestScheduler,
    req_id: u32,
    prompt_tokens: usize,
) -> PrefillRunMetrics {
    let handle = add(s, req_id, prompt_tokens, 1);
    let mut launches = 0usize;
    let mut prefill_discoveries = 0usize;
    let mut total_discoveries = 0usize;
    let mut init_origin = PlanOrigin::Ordinary;
    let mut prefill_ns = 0u64;
    let mut sequence = Vec::new();
    while s.request(handle).is_ok() {
        let plan = s.plan().expect("request must make progress");
        let dur = realistic_sm120_duration_ns(plan.kind, plan.token_capacity);
        if plan.origin == PlanOrigin::Discovery {
            total_discoveries += 1;
        }
        if plan.kind == GraphKind::Init {
            init_origin = plan.origin;
        }
        if plan.kind.is_prefill() {
            launches += 1;
            if plan.origin == PlanOrigin::Discovery {
                prefill_discoveries += 1;
            }
            prefill_ns += dur;
            sequence.push((plan.kind, plan.token_capacity, plan.lanes[0].tokens, plan.origin));
        }
        let fence = Fence(s.submitted.0 + 1);
        s.commit(&plan, fence).unwrap();
        s.advance_to(s.now_ns + dur).unwrap();
        complete_timed(s, &plan, fence, 0, true, gpu_time(dur));
    }
    PrefillRunMetrics {
        launches,
        prefill_discoveries,
        total_discoveries,
        init_origin,
        prefill_ns,
        sequence,
    }
}

#[test]
fn cold_deepseek_16k_prefill_uses_natural_fit_discovery() {
    let cases: [(&str, usize, usize, usize, usize); 6] = [
        // (label, prompt_tokens, expected_launches, expected_req1_prefill_disc, expected_tail_cap)
        ("8K", 8_192, 1, 1, 8_192),
        ("16K", 16_384, 1, 1, 16_384),
        ("32K", 32_768, 2, 2, 16_384),
        ("64K", 65_536, 4, 2, 16_384),
        ("124K", 126_976, 8, 2, 12_288),
        ("124000", 124_000, 8, 2, 10_240),
    ];
    for (label, prompt, expected_launches, expected_req1_disc, expected_tail_cap) in cases {
        let mut s = cold_deepseek_16k_engine(true);
        for req in 1..=3u32 {
            let m = run_cold_request_metrics(&mut s, req, prompt);
            let ms = m.prefill_ns as f64 / 1e6;
            let tok_s = prompt as f64 / (ms / 1e3);
            let seq: Vec<String> = m
                .sequence
                .iter()
                .map(|(k, c, t, o)| {
                    let tag = match k {
                        GraphKind::TerminalPrefill => "T",
                        _ => "P",
                    };
                    let d = if *o == PlanOrigin::Discovery { "*" } else { "" };
                    format!("{tag}{c}({t}){d}")
                })
                .collect();
            println!(
                "AB prompt={label}({prompt}) req={req} launches={} prefill_disc={} total_disc={} init={:?} ms={ms:.2} tok_s={tok_s:.0} seq=[{}]",
                m.launches,
                m.prefill_discoveries,
                m.total_discoveries,
                m.init_origin,
                seq.join(",")
            );
            assert_eq!(m.launches, expected_launches, "{label} req={req} launches");
            assert_eq!(
                m.prefill_discoveries,
                if req == 1 { expected_req1_disc } else { 0 },
                "{label} req={req} prefill discoveries"
            );
            assert_eq!(
                m.init_origin,
                if req == 1 { PlanOrigin::Discovery } else { PlanOrigin::Ordinary },
                "{label} req={req} init origin"
            );
            for &(kind, cap, _, _) in &m.sequence[..m.sequence.len() - 1] {
                assert_eq!((kind, cap), (GraphKind::Prefill, 16_384), "{label} req={req} full chunk");
            }
            let &(last_kind, last_cap, _, _) = m.sequence.last().unwrap();
            assert_eq!(
                (last_kind, last_cap),
                (GraphKind::TerminalPrefill, expected_tail_cap),
                "{label} req={req} terminal chunk"
            );
        }
    }

    // Without TerminalPrefill catalog, a cold 124K prompt also runs 7x Prefill(16384) + Prefill(12288).
    let mut no_term = cold_deepseek_16k_engine(false);
    let r1 = run_cold_request_metrics(&mut no_term, 1, 126_976);
    assert_eq!((r1.launches, r1.prefill_discoveries), (8, 2));
    assert_eq!(
        r1.sequence.iter().map(|&(_, cap, _, _)| cap).collect::<Vec<_>>(),
        vec![16_384, 16_384, 16_384, 16_384, 16_384, 16_384, 16_384, 12_288]
    );
    let r2 = run_cold_request_metrics(&mut no_term, 2, 126_976);
    assert_eq!((r2.launches, r2.prefill_discoveries, r2.total_discoveries), (8, 0, 0));
}

#[test]
fn measured_faster_smaller_prefill_still_beats_larger_natural_fit_by_value_rate() {
    let mut s = cold_deepseek_16k_engine(false);
    // Measure Prefill(8192) at 100 ms (81.92 tok/ms), leaving every other prefill unmeasured.
    set_cost(&mut s, GraphKind::Init, 1, 1, 150_000);
    set_cost(&mut s, GraphKind::Snapshot, 1, 1, 500_000);
    set_cost(&mut s, GraphKind::Prefill, 1, 8_192, 100 * MS);

    let handle = add(&mut s, 1, 32_768, 1);
    let init = measured_step(&mut s, 150_000, 0);
    assert_eq!(init.kind, GraphKind::Init);

    // Chunk 1 discovers the unmeasured natural-fit Prefill(16384) at 245 ms (66.87 tok/ms).
    let first = measured_step(&mut s, 245 * MS, 0);
    assert_eq!(
        (first.kind, first.token_capacity, first.origin),
        (GraphKind::Prefill, 16_384, PlanOrigin::Discovery)
    );

    // Chunks 2 and 3 have 16384 and 8192 remaining: measured Prefill(8192) beats Prefill(16384)
    // by ordinary ValueRate (81.92 vs 66.87 tok/ms), and unmeasured smaller shapes do not preempt.
    let second = measured_step(&mut s, 100 * MS, 0);
    assert_eq!(
        (second.kind, second.token_capacity, second.origin),
        (GraphKind::Prefill, 8_192, PlanOrigin::Ordinary)
    );
    let third = measured_step(&mut s, 100 * MS, 0);
    assert_eq!(
        (third.kind, third.token_capacity, third.origin),
        (GraphKind::Prefill, 8_192, PlanOrigin::Ordinary)
    );
    assert_eq!(s.request(handle).unwrap().consumed_tokens, 32_768);
}

#[test]
fn refresh_start_still_calibrates_stale_smaller_prefill_shapes() {
    let mut s = cold_deepseek_16k_engine(false);
    set_cost(&mut s, GraphKind::Init, 1, 1, 150_000);
    set_cost(&mut s, GraphKind::Snapshot, 1, 1, 500_000);
    set_cost(&mut s, GraphKind::Prefill, 1, 8_192, 130 * MS);
    set_cost(&mut s, GraphKind::Prefill, 1, 16_384, 245 * MS);

    // Expire Prefill(8192) while keeping Init, Snapshot, and Prefill(16384) fresh.
    s.advance_to(s.now_ns + s.policy.estimate_ttl_ns).unwrap();
    set_cost(&mut s, GraphKind::Init, 1, 1, 150_000);
    set_cost(&mut s, GraphKind::Snapshot, 1, 1, 500_000);
    set_cost(&mut s, GraphKind::Prefill, 1, 16_384, 245 * MS);

    let handle = add(&mut s, 1, 32_768, 1);
    let init = measured_step(&mut s, 150_000, 0);
    assert_eq!((init.kind, init.origin), (GraphKind::Init, PlanOrigin::Ordinary));

    // With full refresh credit, RefreshStart probes stale Prefill(8192); unmeasured smaller
    // capacities (256..6144, 10240..14336) never trigger Discovery.
    s.refresh.credit_ns = refresh::CREDIT_CAP_NS;
    let probe = measured_step(&mut s, 130 * MS, 0);
    let key_8k = cost::Key {
        drafts: 0,
        kind: GraphKind::Prefill,
        batch: 1,
        tokens: 8_192,
        prefill: 0,
        packed: 0,
    };
    assert_eq!(
        (probe.kind, probe.token_capacity, probe.origin),
        (GraphKind::Prefill, 8_192, PlanOrigin::RefreshStart(key_8k))
    );
    let next = measured_step(&mut s, 245 * MS, 0);
    assert_eq!(
        (next.kind, next.token_capacity, next.origin),
        (GraphKind::Prefill, 16_384, PlanOrigin::Ordinary)
    );
    assert_eq!(s.request(handle).unwrap().consumed_tokens, 24_576);
}

#[test]
fn cold_scored_prefill_checkpoint_cuts_and_atomic_spans_use_natural_fit_discovery() {
    // 1. Cold ScoredPrefill runs 32K in two 16384 chunks without stepping down.
    let mut scored = cold_deepseek_16k_engine(false);
    scored.scored_prefill_graphs(&DEEPSEEK_16K_PREFILL_CATALOG).unwrap();
    let mut graphs = super::tests::duration_graphs(1);
    graphs.retain(|g| g.kind != GraphKind::Prefill);
    for &capacity in &DEEPSEEK_16K_PREFILL_CATALOG {
        for (kind, base) in [(GraphKind::Prefill, 100usize), (GraphKind::ScoredPrefill, 2000)] {
            graphs.push(crate::execution::GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
                tuned_bindings: vec![],
                confidence_width: 0,
                name: format!("{kind:?}-{capacity}"),
                kind,
                sampling_mode: SamplingMode::General,
                draft_tokens: 0,
                handle: base + capacity,
                batch_capacity: 1,
                token_capacity: capacity,
                packed_token_capacity: 0,
                prefill_capacity: 0,
                estimated_duration_ns: 0,
                input_bindings: vec![],
            });
        }
    }
    scored.graph_durations(&graphs).unwrap();
    let h = scored
        .admit(RequestSpec {
            prompt: vec![7; 32_768],
            message_boundaries: vec![],
            conditioning: vec![],
            max_new_tokens: 1,
            grammar_constrained: false,
            prompt_logprobs: true,
            prefill_only: false,
            growable_output: false,
            preserve_message_anchor: false,
            cache_write_policy: Default::default(),
        })
        .unwrap();
    assert_eq!(measured_step(&mut scored, 150_000, 0).kind, GraphKind::Init);
    let c1 = measured_step(&mut scored, 250 * MS, 0);
    assert_eq!(
        (c1.kind, c1.token_capacity, c1.lanes[0].tokens, c1.origin),
        (GraphKind::ScoredPrefill, 16_384, 16_384, PlanOrigin::Discovery)
    );
    let c2 = measured_step(&mut scored, 250 * MS, 0);
    assert_eq!(
        (c2.kind, c2.token_capacity, c2.lanes[0].tokens, c2.origin),
        (GraphKind::ScoredPrefill, 16_384, 16_384, PlanOrigin::Ordinary)
    );
    assert_eq!(scored.request(h).unwrap().consumed_tokens, 32_768);

    // 2. Cold checkpoint anchor cut discovers tightest fit (1024 for 1000), then tightest fit
    // for remaining tail (4096 for 3096), without probing 256/512/2048.
    let mut cut_sched = cold_deepseek_16k_engine(false);
    let h = cut_sched
        .admit(RequestSpec {
            prompt: vec![8; 4_096],
            message_boundaries: vec![1_000],
            conditioning: vec![],
            max_new_tokens: 4,
            grammar_constrained: false,
            prompt_logprobs: false,
            prefill_only: false,
            growable_output: false,
            preserve_message_anchor: false,
            cache_write_policy: Default::default(),
        })
        .unwrap();
    assert_eq!(measured_step(&mut cut_sched, 150_000, 0).kind, GraphKind::Init);
    let anchor_chunk = measured_step(&mut cut_sched, 30 * MS, 0);
    assert_eq!(
        (anchor_chunk.token_capacity, anchor_chunk.lanes[0].tokens, anchor_chunk.origin),
        (1_024, 1_000, PlanOrigin::Discovery)
    );
    assert_eq!(measured_step(&mut cut_sched, 500_000, 0).kind, GraphKind::Snapshot);
    let tail_chunk = measured_step(&mut cut_sched, 72 * MS, 0);
    assert_eq!(
        (tail_chunk.token_capacity, tail_chunk.lanes[0].tokens, tail_chunk.origin),
        (4_096, 3_096, PlanOrigin::Discovery)
    );
    assert_eq!(cut_sched.request(h).unwrap().consumed_tokens, 4_096);

    // 3. Cold atomic prefill span (10000..17000 inside 20000) achieves max single-step work
    // 10000, so natural-fit discovery picks 10240 first, then 10240 for the remaining 10000.
    let mut span_sched = cold_deepseek_16k_engine(false);
    let h = add(&mut span_sched, 9, 20_000, 4);
    span_sched.set_prefill_spans(h, &[10_000..17_000]).unwrap();
    assert_eq!(measured_step(&mut span_sched, 150_000, 0).kind, GraphKind::Init);
    let s1 = measured_step(&mut span_sched, 158 * MS, 0);
    assert_eq!(
        (s1.token_capacity, s1.lanes[0].tokens, s1.origin),
        (10_240, 10_000, PlanOrigin::Discovery)
    );
    let s2 = measured_step(&mut span_sched, 158 * MS, 0);
    assert_eq!(
        (s2.token_capacity, s2.lanes[0].tokens, s2.origin),
        (10_240, 10_000, PlanOrigin::Ordinary)
    );
    assert_eq!(span_sched.request(h).unwrap().consumed_tokens, 20_000);
}

fn retention_engine(pages: u32, snapshots: u32) -> RequestScheduler {
    let mut s = RequestScheduler::new(
        [19; 32],
        SchedulerLimits {
            max_active: 2,
            request_slots: 2,
            max_sequence_tokens: 16_384,
            prefill_chunk_size: 512,
            pages,
            snapshots,
        },
        SchedulerCapabilities {
            completion_token_capacity: 16,
            vocabulary: 1024,
            page_tokens: 64,
            vision: crate::model::VisionCapabilities::disabled(),
            extra_features_per_image: 0,
            draft_pages_per_request: 0,
            completion_inputs: vec![],
            async_grammar_graphs: vec![],
            speculative_allocations: vec![],
            state_rows_per_request: None,
            core_parameters: vec![],
        },
    )
    .unwrap();
    s.prefill_graphs(&[64, 128, 256, 512]).unwrap();
    let mut graphs = super::tests::duration_graphs(2);
    for g in &mut graphs {
        g.estimated_duration_ns = match g.kind {
            GraphKind::Prefill => 2 * MS + g.token_capacity as u64 * MS / 64,
            GraphKind::Decode => 10 * MS,
            GraphKind::Snapshot => MS,
            _ => MS / 10,
        };
    }
    s.measured_graph_durations(&graphs).unwrap();
    s
}

/// Drives one request end-to-end through `admit`, `plan`, `commit`, `complete`, and `finish`,
/// returning `(admission_reused_tokens, emitted_tokens)`.
fn run_turn_to_completion(
    s: &mut RequestScheduler,
    prompt: Vec<u32>,
    message_boundaries: Vec<usize>,
    max_new_tokens: u32,
) -> (u64, Vec<u32>) {
    let h = s
        .admit(RequestSpec {
            prompt,
            message_boundaries,
            conditioning: vec![],
            max_new_tokens,
            grammar_constrained: false,
            prompt_logprobs: false,
            prefill_only: false,
            growable_output: false,
            preserve_message_anchor: false,
            cache_write_policy: Default::default(),
        })
        .unwrap();
    let reused = s.request(h).unwrap().admission_reused_tokens;
    let mut emitted = Vec::new();
    while s.request(h).is_ok() {
        let plan = s.plan().expect("active request must make progress");
        let fence = Fence(s.submitted.0 + 1);
        s.commit(&plan, fence).unwrap();
        let dur = plan.estimated_duration_ns();
        s.advance_to(s.now_ns + dur).unwrap();
        let records = completion_records(s, &plan, fence, 0);
        let tokens = s.complete(fence, &records, gpu_time(dur)).unwrap();
        for token in tokens {
            if token.request == h {
                emitted.push(token.token);
            }
            s.published_output(token.request, fence).unwrap();
        }
        if s.request(h)
            .is_ok_and(|r| r.phase == RequestPhase::Finishing && r.pending == 0)
        {
            s.finish(h).unwrap();
        }
    }
    (reused, emitted)
}

#[test]
fn policy_reverse_order_large_document_revisits_preserve_anchors_under_short_answers() {
    // 12-snapshot pool serving 8 distinct 1,536-token document+question requests (Anchor at
    // prompt end 1,536, short 24-token JSON reply). Under pure-LRU terminal eviction, 12 rows
    // hold only 6 documents (6 anchors + 6 terminal endpoints). With age-discounted marginal-value
    // budgeting on Endpoint captures, short 24-token replies skip recent 1,536-token Anchors and
    // evict older Endpoint leaves instead, preserving 7/8 document Anchors on reverse revisit
    // while still letting doc 7's Anchor reap doc 0's oldest Anchor by LRU.
    let mut s = retention_engine(256, 12);
    let docs: Vec<Vec<u32>> = (0..8u32)
        .map(|i| {
            let mut d = vec![100 + i; 1_536];
            d[0] = 500 + i;
            d
        })
        .collect();

    for doc in &docs {
        let (reused, emitted) = run_turn_to_completion(&mut s, doc.clone(), vec![1_536], 25);
        assert_eq!(reused, 0);
        assert_eq!(emitted.len(), 25);
    }

    let mut full_doc_hits = 0usize;
    for (i, doc) in docs.iter().enumerate().rev() {
        let mut prompt = doc.clone();
        prompt.extend(vec![800 + i as u32; 32]);
        let (reused, _) = run_turn_to_completion(&mut s, prompt, vec![1_536], 25);
        if reused == 1_536 {
            full_doc_hits += 1;
        }
    }
    assert!(
        full_doc_hits >= 7,
        "expected at least 7/8 document anchors to survive short 24-token terminal captures, got {full_doc_hits}/8"
    );
}

#[test]
fn policy_steady_state_multiturn_chat_retains_terminal_checkpoints_without_starvation() {
    // 3 interleaved multi-turn chat sessions over 6 turns each (18 turns total) in a small
    // 8-snapshot pool that fills completely by turn 2. Active sessions must keep reusing prior
    // turns' 128-token assistant replies in steady state via interior compaction and Endpoint LRU.
    let mut s = retention_engine(512, 8);
    let mut histories: Vec<Vec<u32>> = (0..3u32)
        .map(|session| vec![100 + session; 128])
        .collect();
    let mut boundaries: Vec<Vec<usize>> = vec![vec![128]; 3];

    let mut steady_state_terminal_hits = 0usize;
    for turn in 0..6u32 {
        for session in 0..3usize {
            let mut prompt = histories[session].clone();
            let user_msg = vec![200 + turn * 10 + session as u32; 64];
            prompt.extend(&user_msg);
            let mut msg_bounds = boundaries[session].clone();
            msg_bounds.push(prompt.len());
            let prior_consumed = histories[session].len() as u64;

            let (reused, emitted) = run_turn_to_completion(&mut s, prompt.clone(), msg_bounds.clone(), 129);
            assert_eq!(emitted.len(), 129);
            if turn >= 3 {
                // Terminal capture saves prompt + first 128 emitted tokens (excluding final pending token).
                let expected_terminal = prior_consumed - 1;
                assert_eq!(
                    reused, expected_terminal,
                    "steady-state turn {turn} of session {session} must reuse prior 128-token reply"
                );
                steady_state_terminal_hits += 1;
            }
            // Append full emitted assistant reply for the next turn's history.
            prompt.extend(&emitted);
            histories[session] = prompt;
            boundaries[session] = msg_bounds;
        }
    }
    assert_eq!(steady_state_terminal_hits, 9);
}

#[test]
fn policy_regime_shift_ages_out_old_large_documents_for_newer_chat_workload() {
    // Phase 1 loads 4 distinct 1,536-token documents into a 6-snapshot pool.
    // Phase 2 shifts to 16 newer 256-token chats with 64-token replies, followed by a 2-turn
    // conversation. Old Phase-1 documents must age out cleanly rather than pinning the pool.
    let mut s = retention_engine(512, 6);
    let old_docs: Vec<Vec<u32>> = (0..4u32)
        .map(|i| vec![100 + i; 1_536])
        .collect();
    for (i, doc) in old_docs.iter().enumerate() {
        let mut prompt = doc.clone();
        prompt.extend(vec![300 + i as u32; 32]);
        let (reused, _) = run_turn_to_completion(&mut s, prompt, vec![1_536], 17);
        assert_eq!(reused, 0);
    }

    for i in 0..16u32 {
        let prompt = vec![400 + i; 256];
        let _ = run_turn_to_completion(&mut s, prompt, vec![224], 65);
    }

    // Old Phase-1 documents should have aged out and been reaped by the newer workload.
    let mut surviving_old = 0usize;
    for doc in &old_docs {
        let mut history = PrefixHistory::new([19; 32]);
        history.append(doc, &[]).unwrap();
        if s.cache.lookup(&history).unwrap().checkpoint.is_some() {
            surviving_old += 1;
        }
    }
    assert_eq!(
        surviving_old, 0,
        "stale Phase-1 document anchors must age out and be reaped by newer traffic"
    );

    // A fresh multi-turn conversation in Phase 2 must retain its 64-token terminal reply.
    let turn1_prompt = vec![900; 256];
    let (reused1, emitted1) = run_turn_to_completion(&mut s, turn1_prompt.clone(), vec![256], 65);
    assert_eq!(reused1, 0);
    let mut turn2_prompt = turn1_prompt;
    turn2_prompt.extend(&emitted1);
    turn2_prompt.extend(vec![901; 32]);
    let (reused2, _) = run_turn_to_completion(&mut s, turn2_prompt, vec![256, 353], 33);
    assert_eq!(
        reused2,
        256 + 64,
        "Phase-2 multi-turn continuation must restore full prompt plus 64-token reply"
    );
}

#[test]
fn policy_regime_shift_ages_out_reused_old_large_documents_for_newer_chat_workload() {
    // Phase 1 loads and reuses 4 distinct 1,536-token documents so all 4 enter the
    // reuse-protected tier inside a snapshot-bound 6-snapshot pool. Phase 2 then shifts to
    // 16 newer 256-token chats with 64-token replies, followed by a 2-turn conversation.
    // Turnover aging must demote and reap all 4 stale reused Phase-1 documents.
    let mut s = retention_engine(512, 6);
    let old_docs: Vec<Vec<u32>> = (0..4u32)
        .map(|i| vec![100 + i; 1_536])
        .collect();
    for (i, doc) in old_docs.iter().enumerate() {
        let mut first = doc.clone();
        first.extend(vec![300 + i as u32; 32]);
        let (reused_first, _) = run_turn_to_completion(&mut s, first, vec![1_536], 17);
        assert_eq!(reused_first, 0);
        let mut second = doc.clone();
        second.extend(vec![350 + i as u32; 32]);
        let (reused_second, _) = run_turn_to_completion(&mut s, second, vec![1_536], 17);
        assert_eq!(reused_second, 1_536);
    }

    for i in 0..16u32 {
        let prompt = vec![400 + i; 256];
        let _ = run_turn_to_completion(&mut s, prompt, vec![224], 65);
    }

    let mut surviving_old = 0usize;
    for doc in &old_docs {
        let mut history = PrefixHistory::new([19; 32]);
        history.append(doc, &[]).unwrap();
        if s.cache.lookup(&history).unwrap().checkpoint.is_some() {
            surviving_old += 1;
        }
    }
    assert_eq!(
        surviving_old, 0,
        "stale reused Phase-1 document anchors must age out and be reaped by newer traffic"
    );

    let turn1_prompt = vec![900; 256];
    let (reused1, emitted1) = run_turn_to_completion(&mut s, turn1_prompt.clone(), vec![256], 65);
    assert_eq!(reused1, 0);
    let mut turn2_prompt = turn1_prompt;
    turn2_prompt.extend(&emitted1);
    turn2_prompt.extend(vec![901; 32]);
    let (reused2, _) = run_turn_to_completion(&mut s, turn2_prompt, vec![256, 353], 33);
    assert_eq!(
        reused2,
        256 + 64,
        "Phase-2 multi-turn continuation must restore full prompt plus 64-token reply"
    );
}

#[test]
fn policy_long_reasoning_reply_reclaims_stale_short_anchors_for_next_turn() {
    // 5-snapshot pool: 4 rows hold older trivial 128-token short-chat Anchors.
    // A new reasoning turn uses the 5th row for its 256-token Anchor and generates 256 consumed
    // reasoning tokens; its terminal capture must outweigh and reap the oldest 128-token Anchor
    // so Turn 2 restores all 512 tokens instead of re-prefilling 256 reasoning tokens.
    let mut s = retention_engine(512, 5);
    for i in 0..4u32 {
        let prompt = vec![100 + i; 128];
        let _ = run_turn_to_completion(&mut s, prompt, vec![128], 1);
    }

    let turn1_prompt = vec![500; 256];
    let (reused1, emitted1) = run_turn_to_completion(&mut s, turn1_prompt.clone(), vec![256], 257);
    assert_eq!(reused1, 0);
    assert_eq!(emitted1.len(), 257);

    let mut turn2_prompt = turn1_prompt;
    turn2_prompt.extend(&emitted1);
    turn2_prompt.extend(vec![501; 32]);
    let (reused2, _) = run_turn_to_completion(&mut s, turn2_prompt, vec![256, 545], 17);
    assert_eq!(
        reused2, 512,
        "Turn 2 must restore prompt (256) plus full reasoning output (256)"
    );
}

#[test]
fn policy_hot_document_anchors_survive_burst_of_short_single_turn_noise() {
    // 6-snapshot pool: 3 hot 2,048-token shared documents (Anchor at 2,048, 16-token reply)
    // fill all 6 rows (A0, T0, A1, T1, A2, T2). A one-off short 128-token chat arrives: its
    // Anchor evicts T0 by LRU, and then its 16-token terminal Endpoint must NOT evict A0
    // (2,048 / (1 + age) > 16), evicting T1 instead so all 3 hot 2,048-token documents survive.
    // Re-visiting each hot document between further noisy short chats keeps all 3 hot Anchors
    // intact while short noisy terminal replies rotate through Endpoint rows.
    let mut s = retention_engine(512, 6);
    let hot_docs: Vec<Vec<u32>> = (0..3u32)
        .map(|i| vec![100 + i; 2_048])
        .collect();
    for doc in &hot_docs {
        let _ = run_turn_to_completion(&mut s, doc.clone(), vec![2_048], 17);
    }

    // One noisy short chat: Anchor evicts T0, 16-token terminal evicts T1 rather than A0.
    let _ = run_turn_to_completion(&mut s, vec![400; 128], vec![128], 17);

    // Every hot 2,048-token document survives and hits its full Anchor prefix.
    for (i, doc) in hot_docs.iter().enumerate() {
        let mut prompt = doc.clone();
        prompt.extend(vec![600 + i as u32; 32]);
        let (reused, _) = run_turn_to_completion(&mut s, prompt, vec![2_048], 17);
        assert_eq!(
            reused, 2_048,
            "hot 2,048-token document {i} must survive a short-reply single-turn interruption"
        );
    }
}

fn large_prefill_engine(prefill_capacities: &[usize], terminal_capacities: &[usize]) -> RequestScheduler {
    prefill_catalog_engine(
        SchedulerLimits {
            max_active: 1,
            request_slots: 1,
            max_sequence_tokens: 131_072,
            prefill_chunk_size: 8192,
            pages: 4096,
            snapshots: 64,
        },
        prefill_capacities,
        terminal_capacities,
        true,
        |_| 10 * MS,
        |_| 12 * MS,
    )
}

#[test]
fn idle_separated_short_requests_accumulate_refresh_credit_and_recover_stale_shape() {
    let prefill_caps = [4096, 6144, 8192];
    let terminal_caps = [128, 4096, 6144, 8192];
    let mut s = large_prefill_engine(&prefill_caps, &terminal_caps);
    let key = |kind, cap| cost::Key { drafts: 0, kind, batch: 1, tokens: cap, prefill: 0, packed: 0 };
    let fast_prefill_ns = |cap: usize| match cap {
        4096 => 88 * MS,
        6144 => 119 * MS,
        8192 => 145 * MS,
        _ => unreachable!(),
    };
    let fast_terminal_ns = |cap: usize| match cap {
        128 => 14 * MS,
        _ => fast_prefill_ns(cap) + 27 * MS,
    };

    // Prefill(8192) is the oldest stale shape with a poisoned 250 ms estimate; Prefill(4096),
    // Prefill(6144), and TerminalPrefill shapes are fresh with Prefill(6144) winning Ordinary.
    let ttl = s.policy.estimate_ttl_ns;
    s.advance_to(1_000 * MS).unwrap();
    set_cost(&mut s, GraphKind::Prefill, 1, 8192, 250 * MS);
    s.advance_to(1_000 * MS + ttl + 1_000 * MS).unwrap();
    set_cost(&mut s, GraphKind::Prefill, 1, 4096, fast_prefill_ns(4096));
    set_cost(&mut s, GraphKind::Prefill, 1, 6144, fast_prefill_ns(6144));
    for &cap in &terminal_caps {
        set_cost(&mut s, GraphKind::TerminalPrefill, 1, cap, fast_terminal_ns(cap));
    }
    s.refresh.credit_ns = 0.0;
    s.assert_idle().unwrap();

    // Serve sequential 64,000-token prompts (< 2,495 ms each) separated by idle gaps.
    // Credit earned across idle gaps funds the refresh of stale Prefill(8192), which then wins.
    let mut ordinary_ns = 0u64;
    let mut refresh_ns = 0u64;
    let mut last_refresh_ns = 0u64;
    let mut first_refresh: Option<cost::Key> = None;
    let mut ordinary_8192_after_recovery = 0usize;

    for req_id in 1u32..=5 {
        let handle = add(&mut s, req_id, 64_000, 1);
        while s.request(handle).is_ok() {
            let plan = s.plan().unwrap();
            let duration = match plan.kind {
                GraphKind::Prefill => fast_prefill_ns(plan.token_capacity),
                GraphKind::TerminalPrefill => fast_terminal_ns(plan.token_capacity),
                _ => MS,
            };
            match plan.origin {
                PlanOrigin::Ordinary => {
                    ordinary_ns += duration;
                    if first_refresh.is_some()
                        && plan.kind == GraphKind::Prefill
                        && plan.token_capacity == 8192
                    {
                        ordinary_8192_after_recovery += 1;
                    }
                }
                PlanOrigin::RefreshStart(target) => {
                    if first_refresh.is_none() {
                        first_refresh = Some(target);
                    }
                    refresh_ns += duration;
                    last_refresh_ns = duration;
                }
                _ => {}
            }
            let fence = Fence(s.submitted.0 + 1);
            s.commit(&plan, fence).unwrap();
            s.advance_to(s.now_ns + duration).unwrap();
            complete_timed(&mut s, &plan, fence, 0, true, gpu_time(duration));
        }
        s.assert_idle().unwrap();
        if req_id == 1 {
            assert!(s.refresh_credit_ns() > 0.0 && s.refresh_credit_ns() < refresh::CREDIT_CAP_NS);
            assert!(first_refresh.is_none());
        }
    }

    assert_eq!(first_refresh, Some(key(GraphKind::Prefill, 8192)));
    assert!(ordinary_8192_after_recovery >= 12);
    // Bound P <= (0.002 / 0.998) * O + D uses the most recent refresh episode duration D.
    assert!(refresh_ns as f64 <= ordinary_ns as f64 * 0.002 / 0.998 + last_refresh_ns as f64);
}

#[test]
fn expensive_stale_shape_does_not_starve_smaller_stale_shapes_under_credit_refill() {
    // Reproduces the D > ttl_ns / 499 starvation hazard: Prefill(8192) costs 145 ms (> 60.12 ms),
    // so repaying its -140 ms refresh debt requires ~72.3 s (> 30 s TTL) of ordinary compute.
    // By the time credit refills to 5 ms, Prefill(8192) has expired again. Oldest-last-touch
    // ordering (observed_at_ns.max(last_attempt_ns)) must still advance to stale Prefill(2048),
    // allowing Prefill(2048) (now genuinely fastest at 30 ms -> 68.3 tok/ms) to recover.
    let prefill_caps = [2048, 6144, 8192];
    let terminal_caps = [128, 2048, 6144, 8192];
    let mut s = large_prefill_engine(&prefill_caps, &terminal_caps);
    let key = |cap| cost::Key { drafts: 0, kind: GraphKind::Prefill, batch: 1, tokens: cap, prefill: 0, packed: 0 };
    let actual_prefill_ns = |cap: usize| match cap {
        2048 => 30 * MS,  // 68.27 tok/ms (true fastest after recovery)
        6144 => 100 * MS, // 61.44 tok/ms (fresh incumbent; faster than 8192 even after 8192 refreshes)
        8192 => 145 * MS, // 56.50 tok/ms (stays slower than 6144, so it re-expires during debt refill)
        _ => unreachable!(),
    };
    let actual_terminal_ns = |cap: usize| match cap {
        128 => 14 * MS,
        _ => actual_prefill_ns(cap) + 20 * MS,
    };

    let ttl = s.policy.estimate_ttl_ns;
    // Prefill(8192) observed at t=1s (stale 300ms); Prefill(2048) at t=2s (stale 200ms > 100ms
    // so it cannot win a 2048-token checkpoint cut as Ordinary before being refreshed).
    s.advance_to(1_000 * MS).unwrap();
    set_cost(&mut s, GraphKind::Prefill, 1, 8192, 300 * MS);
    s.advance_to(2_000 * MS).unwrap();
    set_cost(&mut s, GraphKind::Prefill, 1, 2048, 200 * MS);
    // Advance past TTL so both 8192 and 2048 are stale; keep 6144 and TerminalPrefill fresh.
    s.advance_to(2_000 * MS + ttl + 1_000 * MS).unwrap();
    set_cost(&mut s, GraphKind::Prefill, 1, 6144, actual_prefill_ns(6144));
    for &cap in &terminal_caps {
        set_cost(&mut s, GraphKind::TerminalPrefill, 1, cap, actual_terminal_ns(cap));
    }
    s.refresh.credit_ns = 0.0;

    let mut probed_targets = Vec::new();
    let mut saw_8192_stale_again_before_2048_probe = false;
    let mut ordinary_ns = 0u64;
    let mut refresh_ns = 0u64;
    let mut last_refresh_ns = 0u64;
    let mut saw_ordinary_2048 = false;

    for req_id in 1u32..=120 {
        // Exact multiple of 6144 (10 * 6144) so Prefill(6144) remains the sole cheapest-cover
        // ordinary winner while Prefill(8192) stays unused and re-expires during debt refill.
        let handle = add(&mut s, req_id, 61_440, 1);
        while s.request(handle).is_ok() {
            let plan = s.plan().unwrap();
            let duration = match plan.kind {
                GraphKind::Prefill => actual_prefill_ns(plan.token_capacity),
                GraphKind::TerminalPrefill => actual_terminal_ns(plan.token_capacity),
                _ => MS,
            };
            match plan.origin {
                PlanOrigin::Ordinary => {
                    ordinary_ns += duration;
                    if plan.kind == GraphKind::Prefill && plan.token_capacity == 2048 {
                        saw_ordinary_2048 = true;
                    }
                }
                PlanOrigin::RefreshStart(target) => {
                    if target == key(2048) && !s.costs.is_fresh(key(8192)) {
                        saw_8192_stale_again_before_2048_probe = true;
                    }
                    if target.kind == GraphKind::Prefill {
                        probed_targets.push(target);
                    }
                    refresh_ns += duration;
                    last_refresh_ns = duration;
                }
                _ => {}
            }
            let fence = Fence(s.submitted.0 + 1);
            s.commit(&plan, fence).unwrap();
            s.advance_to(s.now_ns + duration).unwrap();
            complete_timed(&mut s, &plan, fence, 0, true, gpu_time(duration));
        }
        s.assert_idle().unwrap();
        if saw_ordinary_2048 {
            break;
        }
    }

    assert!(
        probed_targets.len() >= 2 && probed_targets[0] == key(8192) && probed_targets[1] == key(2048),
        "expected first probe on oldest stale 8192, then second probe on 2048 without starvation; got {probed_targets:?}"
    );
    assert!(
        saw_8192_stale_again_before_2048_probe,
        "Prefill(8192) must have re-expired during credit refill before Prefill(2048) was probed"
    );
    assert!(saw_ordinary_2048, "smaller stale shape 2048 must recover and become Ordinary winner");
    // Bound P <= (0.002 / 0.998) * O + D uses the most recent refresh episode duration D.
    assert!(refresh_ns as f64 <= ordinary_ns as f64 * 0.002 / 0.998 + last_refresh_ns as f64);
}

#[test]
fn balanced_unexcluded_decoders_maximize_throughput_without_delivery_or_age_penalty() {
    // Without excluded decoders, served-time delivery fairness (+q_i) and excluded-only
    // waiting age (sigma_i = 0, zero excluded wait) add no T-dependent penalty against
    // deeper speculation that yields higher tok/s (P=6: 2.75/38ms = 72.4 tok/s vs P=3: 2.15/31ms = 69.4 tok/s).
    let mut s = interactive_engine(4, true);
    set_cost(&mut s, GraphKind::Decode, 1, 1, 22 * MS);
    set_cost(&mut s, GraphKind::Speculative, 1, 3, 31 * MS);
    set_cost(&mut s, GraphKind::Speculative, 1, 8, 38 * MS);
    set_cost(&mut s, GraphKind::Speculative, 4, 3, 34 * MS);
    set_cost(&mut s, GraphKind::Speculative, 4, 8, 41 * MS);

    let add_decoder = |s: &mut RequestScheduler, id: u32| {
        let h = add(s, id, 64, 512);
        let now = s.now_ns;
        let r = s.request_mut(h).unwrap();
        r.phase = RequestPhase::Decode;
        r.consumed_tokens = 64;
        r.scheduled_consumed = 64;
        r.generated_tokens = 1;
        r.accounting.last_output_ns = Some(now);
        // Survival ~ [0.70, 0.45, 0.25, 0.20, 0.15, 0.0, 0.0] -> E(3)=2.15, E(8)=2.75.
        for _ in 0..64 {
            r.acceptance
                .observe(0, 7, 1, true, Some(&[0.70, 0.45, 0.25, 0.20, 0.15, 0.0, 0.0]));
        }
        h
    };

    // 1) Solo decoder: delivery fairness and age price remain active in lane_values,
    //    sigma_i = 0, and balanced policy picks max-tok/s width 8.
    let h1 = add_decoder(&mut s, 1);
    let (values, age_price, _) = s.lane_values(0);
    assert!(values[h1.slot as usize].delivery > 0.0);
    assert!(age_price > 0.0);
    assert_eq!(values[h1.slot as usize].reference_delivery_ms, 0.0);
    let solo_plan = s.plan().unwrap();
    assert_eq!(solo_plan.kind, GraphKind::Speculative);
    assert_eq!(solo_plan.token_capacity, 8);

    // 2) Full uncontended batch (B=4 decoders all served by batch=4 graph):
    //    zero excluded decoders -> sigma_i = 0, and balanced policy STILL picks max-tok/s width 8.
    let _h2 = add_decoder(&mut s, 2);
    let _h3 = add_decoder(&mut s, 3);
    let _h4 = add_decoder(&mut s, 4);
    let batch_plan = s.plan().unwrap();
    assert_eq!(batch_plan.kind, GraphKind::Speculative);
    assert_eq!(batch_plan.batch_capacity, 4);
    assert_eq!(batch_plan.token_capacity, 8);
}

#[test]
fn oversubscribed_decoders_incur_excluded_wait_and_protect_skipped_lanes() {
    // With 8 active decoders and max batch 4, 4 decoders are genuinely excluded each round.
    // The reference excluded wait is sigma_i = (8 - 4) * (T_ref / 4) > 0, and skipped
    // decoders accumulate higher delivery prices and waiting ages than served decoders.
    let mut s = interactive_engine(8, true);
    set_cost(&mut s, GraphKind::Speculative, 4, 1, 20 * MS);
    set_cost(&mut s, GraphKind::Speculative, 4, 8, 40 * MS);
    // Disable larger batch shapes so K = 8 genuinely exceeds max batch capacity 4.
    s.speculative_catalog.retain(|&(batch, _)| batch <= 4);

    let handles: Vec<_> = (1..=8)
        .map(|id| {
            let h = add(&mut s, id, 64, 512);
            let now = s.now_ns;
            let r = s.request_mut(h).unwrap();
            r.phase = RequestPhase::Decode;
            r.consumed_tokens = 64;
            r.scheduled_consumed = 64;
            r.generated_tokens = 1;
            r.accounting.last_output_ns = Some(now);
            h
        })
        .collect();

    let (values, _, _) = s.lane_values(0);
    // Best per-delivery graph is batch=4, T=20ms -> sigma_i = (8 - 4) * (20 / 4) = 20ms.
    assert!((values[handles[0].slot as usize].reference_delivery_ms - 20.0).abs() < 1e-9);

    // Execute one round serving 4 decoders; the 4 excluded decoders must be selected next.
    let first = s.plan().unwrap();
    assert_eq!(first.lanes.len(), 4);
    let served_first: Vec<_> = first.lanes.iter().map(|l| l.request).collect();
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&first, fence).unwrap();
    s.advance_to(s.now_ns + 40 * MS).unwrap();
    complete_timed(&mut s, &first, fence, 0, true, gpu_time(40 * MS));

    let second = s.plan().unwrap();
    assert_eq!(second.lanes.len(), 4);
    for lane in &second.lanes {
        assert!(
            !served_first.contains(&lane.request),
            "skipped decoder must be prioritized ahead of just-served cohort"
        );
    }
}

#[test]
fn simultaneous_burst_coalesces_prefills_into_full_decode_batches() {
    assert!(engine(2, false)
        .configure_policy(PolicyConfig {
            coalescing_horizon_tokens: -1.0,
            ..Default::default()
        })
        .is_err());

    let run_burst = |coalescing_horizon_tokens: f64, staggered: bool| {
        let mut s = interactive_engine(8, false);
        s.prefill_graphs(&[512, 1024, 2048, 4096]).unwrap();
        s.configure_policy(PolicyConfig {
            coalescing_horizon_tokens,
            ..Default::default()
        })
        .unwrap();
        set_cost(&mut s, GraphKind::Prefill, 1, 512, 144 * MS);
        set_cost(&mut s, GraphKind::Prefill, 1, 1024, 280 * MS);
        set_cost(&mut s, GraphKind::Prefill, 1, 2048, 550 * MS);
        set_cost(&mut s, GraphKind::Prefill, 1, 4096, 1080 * MS);
        set_cost(&mut s, GraphKind::Decode, 1, 1, 27 * MS);
        set_cost(&mut s, GraphKind::Decode, 2, 1, 30 * MS);
        set_cost(&mut s, GraphKind::Decode, 4, 1, 37 * MS);
        set_cost(&mut s, GraphKind::Decode, 8, 1, 48_500_000);
        let mut handles = vec![add(&mut s, 1, 512, 128)];
        if staggered {
            // Advance request 1 into Decode so requests 2..4 arrive with zero waiting age,
            // isolating coalescing's immediate zero-age batch-efficiency incentive.
            while s.request(handles[0]).unwrap().phase != RequestPhase::Decode {
                step(&mut s, 0);
            }
            for id in 2..=4 {
                handles.push(add(&mut s, id, 512, 128));
            }
        } else {
            for id in 2..=4 {
                handles.push(add(&mut s, id, 512, 128));
            }
        }
        let mut sub_batch_decodes = 0usize;
        let mut full_batch_decodes = 0usize;
        for _ in 0..400 {
            if handles.iter().all(|h| s.request(*h).is_err()) {
                break;
            }
            let plan = step(&mut s, 0);
            if plan.kind == GraphKind::Decode {
                if plan.lanes.len() == 4 {
                    full_batch_decodes += 1;
                } else {
                    sub_batch_decodes += 1;
                }
            }
        }
        (sub_batch_decodes, full_batch_decodes, s.now_ns)
    };

    // On staggered zero-age arrivals behind an active B=1 decoder, coalescing independently
    // eliminates sub-batch decode fragmentation before waiting age builds up.
    let (stag_base_sub, _, stag_base_ns) = run_burst(0.0, true);
    let (stag_coal_sub, stag_coal_full, stag_coal_ns) =
        run_burst(PolicyConfig::default().coalescing_horizon_tokens, true);
    assert!(
        stag_base_sub > stag_coal_sub && stag_coal_sub == 0,
        "expected coalescing to eliminate sub-batch decode fragmentation on zero-age arrivals: base_sub={stag_base_sub}, coal_sub={stag_coal_sub}"
    );
    assert!(stag_coal_full >= 120, "expected full B=4 decode rounds, got {stag_coal_full}");
    assert!(stag_coal_ns < stag_base_ns, "coalesced burst makespan {stag_coal_ns} should beat baseline {stag_base_ns}");

    // On simultaneous arrivals, default balanced policy keeps zero sub-batch fragmentation
    // and coalescing does not regress makespan or sub-batch rounds vs coalescing-off.
    let (sim_base_sub, _, sim_base_ns) = run_burst(0.0, false);
    let (sim_coal_sub, sim_coal_full, sim_coal_ns) =
        run_burst(PolicyConfig::default().coalescing_horizon_tokens, false);
    assert_eq!(sim_coal_sub, 0, "expected zero sub-batch fragmentation on simultaneous burst");
    assert!(sim_coal_sub <= sim_base_sub);
    assert!(sim_coal_ns <= sim_base_ns);
    assert!(sim_coal_full >= 120, "expected full B=4 decode rounds, got {sim_coal_full}");
}

fn coalescing_bonus(s: &mut RequestScheduler, slot: usize) -> f64 {
    let saved = s.policy.clone();
    let (with_vals, _, with_scale) = s.lane_values(0);
    let with_unscaled = with_vals[slot].prefill_token * with_scale.exp();
    s.policy.coalescing_horizon_tokens = 0.0;
    let (without_vals, _, without_scale) = s.lane_values(0);
    let without_unscaled = without_vals[slot].prefill_token * without_scale.exp();
    s.policy = saved;
    (with_unscaled - without_unscaled).max(0.0)
}

fn add_active_decoder(s: &mut RequestScheduler, id: u32, prompt: usize, rem: u32) -> RequestHandle {
    let handle = add(s, id, prompt, rem + 1);
    let req = s.request_mut(handle).unwrap();
    req.phase = RequestPhase::Decode;
    req.consumed_tokens = prompt as u64;
    req.scheduled_consumed = prompt as u64;
    req.generated_tokens = 1;
    handle
}

#[test]
fn coalescing_horizon_averages_active_decoder_budgets_across_cohort() {
    let setup = |decoder_rems: &[u32], prefill_max_new: u32| -> (RequestScheduler, usize) {
        let mut s = interactive_engine(8, false);
        set_cost(&mut s, GraphKind::Prefill, 1, 512, 100 * MS);
        set_cost(&mut s, GraphKind::Decode, 1, 1, 15 * MS);
        set_cost(&mut s, GraphKind::Decode, 2, 1, 20 * MS);
        set_cost(&mut s, GraphKind::Decode, 4, 1, 24 * MS);
        for (idx, &rem) in decoder_rems.iter().enumerate() {
            add_active_decoder(&mut s, (idx + 1) as u32, 64, rem);
        }
        let prefill = add(&mut s, 99, 512, prefill_max_new);
        (s, prefill.slot as usize)
    };

    // Mixed cohort: one near-EOS decoder (rem = 1) and one long decoder (rem = 100).
    // Cohort-mean horizon is (min(1, 64) + min(100, 64)) / 2 = 32.5.
    let (mut mixed, p_slot) = setup(&[1, 100], 128);
    let mixed_bonus = coalescing_bonus(&mut mixed, p_slot);
    let base_rate = 2.0 / 20.0;
    let next_rate = 3.0 / 24.0;
    let surplus = PolicyConfig::default().output_token_value * 3.0 * (1.0 - base_rate / next_rate);
    let expected_mixed = (surplus * 32.5) / 512.0;
    assert!(
        (mixed_bonus - expected_mixed).abs() < 1e-9,
        "mixed cohort coalescing bonus {mixed_bonus} should equal cohort-mean {expected_mixed}"
    );

    // Heterogeneous n=3 cohort: rem = [1, 20, 100] with ph = 64 gives
    // cohort-mean horizon (1 + 20 + 64) / 3 = 85 / 3.
    let (mut three, p_three) = setup(&[1, 20, 100], 128);
    let three_bonus = coalescing_bonus(&mut three, p_three);
    let three_base = 3.0 / 24.0;
    let three_next = 4.0 / 24.0;
    let three_surplus =
        PolicyConfig::default().output_token_value * 4.0 * (1.0 - three_base / three_next);
    let expected_three = (three_surplus * ((1.0 + 20.0 + 64.0) / 3.0)) / 512.0;
    assert!(
        (three_bonus - expected_three).abs() < 1e-9,
        "n=3 cohort coalescing bonus {three_bonus} should equal cohort-mean {expected_three}"
    );

    // KV-headroom-clamped decoder (max_sequence_tokens - scheduled_consumed = 2 < max_new - generated = 100)
    // alongside two long decoders (rem = 100) gives cohort-mean horizon (2 + 64 + 64) / 3.
    // Note: KV-headroom clamping is Rust-specific (`scripts/scheduling_sim/simulator.py` tracks
    // `max_new_tokens - generated` only).
    let (mut kv_clamped, p_kv) = setup(&[100, 100, 100], 128);
    let kv_limit = kv_clamped.limits.max_sequence_tokens as u64;
    let d0_req = kv_clamped.slots[0].request.as_mut().unwrap();
    d0_req.consumed_tokens = kv_limit - 2;
    d0_req.scheduled_consumed = kv_limit - 2;
    let kv_bonus = coalescing_bonus(&mut kv_clamped, p_kv);
    let expected_kv = (three_surplus * ((2.0 + 64.0 + 64.0) / 3.0)) / 512.0;
    assert!(
        (kv_bonus - expected_kv).abs() < 1e-9,
        "KV-headroom-clamped cohort bonus {kv_bonus} should equal cohort-mean {expected_kv}"
    );

    // Single-decoder cohort matches exact min(horizon, post_prefill, rem).
    let (mut single, p_single) = setup(&[10], 128);
    let single_bonus = coalescing_bonus(&mut single, p_single);
    let single_base = 1.0 / 15.0;
    let single_next = 2.0 / 20.0;
    let single_surplus =
        PolicyConfig::default().output_token_value * 2.0 * (1.0 - single_base / single_next);
    let expected_single = (single_surplus * 10.0) / 512.0;
    assert!(
        (single_bonus - expected_single).abs() < 1e-9,
        "single-decoder coalescing bonus {single_bonus} should equal {expected_single}"
    );

    // Zero active decoders and single-token prefillers produce zero coalescing bonus.
    let (mut no_decoders, p_no_dec) = setup(&[], 128);
    assert_eq!(coalescing_bonus(&mut no_decoders, p_no_dec), 0.0);
    let (mut one_tok_prefill, p_one_tok) = setup(&[1, 100], 1);
    assert_eq!(coalescing_bonus(&mut one_tok_prefill, p_one_tok), 0.0);
}

#[test]
fn coalescing_speculative_mean_output_averages_per_decoder_budgets() {
    let make_spec_scheduler = |b4_w1_ms: u64, packed_b4: Option<(usize, u64)>| -> (RequestScheduler, RequestHandle, usize) {
        let mut s = engine(4, true);
        let mut graphs = super::tests::duration_graphs(4);
        graphs.retain(|g| g.kind != GraphKind::Speculative);
        graphs.push(crate::execution::GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
            tuned_bindings: vec![],
            name: "speculative-b2-d7-w8-p16".to_string(),
            kind: GraphKind::Speculative,
            sampling_mode: SamplingMode::General,
            confidence_width: 0,
            draft_tokens: 7,
            handle: 1,
            batch_capacity: 2,
            token_capacity: 8,
            packed_token_capacity: 16,
            prefill_capacity: 0,
            estimated_duration_ns: 20 * MS,
            input_bindings: vec![],
        });
        graphs.push(crate::execution::GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
            tuned_bindings: vec![],
            name: "speculative-b4-d0-w1-p4".to_string(),
            kind: GraphKind::Speculative,
            sampling_mode: SamplingMode::General,
            confidence_width: 0,
            draft_tokens: 0,
            handle: 2,
            batch_capacity: 4,
            token_capacity: 1,
            packed_token_capacity: 4,
            prefill_capacity: 0,
            estimated_duration_ns: b4_w1_ms * MS,
            input_bindings: vec![],
        });
        let mut registered = vec![(2, 8), (4, 1)];
        if let Some((packed_tokens, nanos_ms)) = packed_b4 {
            graphs.push(crate::execution::GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
                tuned_bindings: vec![],
                name: format!("speculative-b4-d7-w8-p{packed_tokens}"),
                kind: GraphKind::Speculative,
                sampling_mode: SamplingMode::General,
                confidence_width: 0,
                draft_tokens: 7,
                handle: 3,
                batch_capacity: 4,
                token_capacity: 8,
                packed_token_capacity: packed_tokens,
                prefill_capacity: 0,
                estimated_duration_ns: nanos_ms * MS,
                input_bindings: vec![],
            });
            registered.push((4, 8));
        }
        s.measured_graph_durations(&graphs).unwrap();
        s.speculative_graphs(&registered).unwrap();
        let d0 = add_active_decoder(&mut s, 1, 64, 1);
        let _d1 = add_active_decoder(&mut s, 2, 64, 100);
        let p0 = add(&mut s, 3, 512, 128);
        (s, d0, p0.slot as usize)
    };

    // Inspect the deterministic population acceptance curve on this engine so expected output
    // is exact and independent of prior tuning constants.
    let (probe, d0, _) = make_spec_scheduler(10, None);
    let curve = probe.powered_curve(probe.request(d0).unwrap(), 1, false);
    let exp8 = super::rounds::forecast_tokens(&curve, 8);
    assert!(exp8 > 1.5, "speculative prior must predict >1.5 tokens at width 8, got {exp8}");
    let cohort_mean_8 = (exp8.min(1.0) + exp8.min(100.0)) / 2.0;

    // 1. Wide B=2 speculative graph beats B=4 width-1 at K=2, while B=4 width-1 beats it at K=3.
    let b4_ms = (25.0 / cohort_mean_8).round().max(1.0) as u64;
    let (mut s, _, p_slot) = make_spec_scheduler(b4_ms, None);
    let rate_a = 2.0 * cohort_mean_8 / 20.0;
    let rate_b_2 = 2.0 / b4_ms as f64;
    let rate_b_3 = 3.0 / b4_ms as f64;
    assert!(rate_a > rate_b_2 && rate_b_3 > rate_a);
    let expected_bonus = PolicyConfig::default().output_token_value
        * 3.0
        * (1.0 - rate_a / rate_b_3)
        * 32.5
        / 512.0;
    let actual_bonus = coalescing_bonus(&mut s, p_slot);
    assert!(
        (actual_bonus - expected_bonus).abs() < 1e-9,
        "speculative coalescing bonus {actual_bonus} should equal cohort-mean {expected_bonus}"
    );

    // 2. When B=4 width-1 is slower than cohort-mean B=2 width-8 even at K=3, surplus vanishes;
    // clamping mean_out to min_i(rem_i) = 1 would erroneously report a positive bonus.
    let slow_b4_ms = (35.0 / cohort_mean_8).ceil() as u64;
    assert!(3.0 / (slow_b4_ms as f64) < rate_a);
    let (mut s_sat, _, p_sat) = make_spec_scheduler(slow_b4_ms, None);
    assert_eq!(coalescing_bonus(&mut s_sat, p_sat), 0.0);

    // 3. Packed host-allocation round (batch=4, packed=12) reduces eff_width from 6 at K=2 to
    // 4 at K=3; cohort-mean reflects the per-decoder expected output at each packed eff_width.
    let (mut s_packed, _, p_packed) = make_spec_scheduler(100, Some((12, 18)));
    let exp6 = super::rounds::forecast_tokens(&curve, 6);
    let exp4 = super::rounds::forecast_tokens(&curve, 4);
    let mean_6 = (exp6.min(1.0) + exp6.min(100.0)) / 2.0;
    let mean_4 = (exp4.min(1.0) + exp4.min(100.0)) / 2.0;
    let base_packed = (2.0 * cohort_mean_8 / 20.0).max(2.0 * mean_6 / 18.0);
    let next_packed = (2.0 * cohort_mean_8 / 20.0).max(3.0 * mean_4 / 18.0);
    assert!(next_packed > base_packed);
    let expected_packed = PolicyConfig::default().output_token_value
        * 3.0
        * (1.0 - base_packed / next_packed)
        * 32.5
        / 512.0;
    let actual_packed = coalescing_bonus(&mut s_packed, p_packed);
    assert!(
        (actual_packed - expected_packed).abs() < 1e-9,
        "packed speculative coalescing bonus {actual_packed} should equal {expected_packed}"
    );
}

#[test]
fn short_prefill_tails_do_not_poison_full_chunk_graph_selection() {
    let mut s = interactive_engine(2, false);
    s.prefill_graphs(&[128, 3584, 4096]).unwrap();
    let observe_prefill = |s: &mut RequestScheduler, cap: usize, work: usize, ns: u64| {
        let step = ScheduledStep {
            draft_tokens: 0,
            kind: GraphKind::Prefill,
            batch_capacity: 1,
            token_capacity: cap,
            packed_token_capacity: 0,
            mixed: None,
            lanes: vec![ScheduledLane {
                request: RequestHandle { slot: 0, generation: 1 },
                start_position: 0,
                tokens: work,
            }],
            requires_feedback: true,
        };
        s.observe_execution(&step, gpu_time(ns));
    };
    observe_prefill(&mut s, 128, 128, 900 * MS);
    observe_prefill(&mut s, 3584, 3584, 7_810 * MS);
    observe_prefill(&mut s, 4096, 4096, 1_760 * MS);
    // Repeated 128-token tails running in the 3584 graph at 1.51 s must not trick the
    // scheduler into choosing 3584 over 4096 for a full 16K prefill.
    for _ in 0..20 {
        observe_prefill(&mut s, 3584, 128, 1_510 * MS);
    }
    let handle = add(&mut s, 1, 16_384, 32);
    initialize(&mut s, handle);
    let plan = s.plan().unwrap();
    assert_eq!(plan.kind, GraphKind::Prefill);
    assert_eq!(plan.token_capacity, 4096);
    assert_eq!(plan.lanes[0].tokens, 4096);
}

#[test]
fn unmeasured_terminal_prefill_discovery_uses_terminal_catalog_and_mixed_respects_alpha() {
    // Unmeasured TerminalPrefill(4096) with prefill catalog [64, 512, 4096] must still
    // be discovered when a 512-token prompt requires terminal completion.
    let mut s = interactive_engine(2, false);
    s.prefill_graphs(&[64, 512, 4096]).unwrap();
    s.terminal_prefill_graphs(&[4096]).unwrap();
    let mut graphs = super::tests::duration_graphs(2);
    graphs.retain(|g| !g.kind.is_prefill() || matches!(g.token_capacity, 64 | 512 | 4096));
    graphs.push(crate::execution::GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
        name: "terminal-4096".into(),
        kind: GraphKind::TerminalPrefill,
        sampling_mode: SamplingMode::General,
        confidence_width: 0,
        draft_tokens: 0,
        handle: 99,
        batch_capacity: 1,
        token_capacity: 4096,
        packed_token_capacity: 0,
        prefill_capacity: 0,
        estimated_duration_ns: 0,
        input_bindings: vec![],
        tuned_bindings: vec![],
    });
    for g in &mut graphs {
        if g.kind == GraphKind::TerminalPrefill {
            g.estimated_duration_ns = 0;
        }
    }
    s.measured_graph_durations(&graphs).unwrap();
    // 1024 > 512 (the largest non-terminal capacity), so completion requires TerminalPrefill(4096);
    // even when deferred_prefill forces a 512-token tail onto TerminalPrefill(4096), discovery must
    // use terminal_prefill_catalog rather than prefill_catalog.
    let handle = add(&mut s, 1, 512, 32);
    s.request_mut(handle).unwrap().deferred_prefill = true;
    initialize(&mut s, handle);
    let plan = s.plan().unwrap();
    assert_eq!(plan.kind, GraphKind::TerminalPrefill);
    assert_eq!(plan.token_capacity, 4096);

    // Mixed service_rates and optimistic_tokens must apply adaptive_verification_alpha.
    let mut m = mixed_engine(2, true, &[(2, 8, 512, 10 * MS)]);
    m.configure_policy(PolicyConfig {
        adaptive_verification_alpha: 2.0,
        ..Default::default()
    })
    .unwrap();
    let d = add(&mut m, 1, 64, 1024);
    ready(&mut m, &[d]);
    for _ in 0..32 {
        m.request_mut(d).unwrap().acceptance.observe(0, 7, 3, true, None);
    }
    let req = m.request(d).unwrap();
    let opt = m.optimistic_tokens(req, 1, 8);
    let expected_opt = super::rounds::forecast_tokens(&m.powered_curve(req, 1, true), 8);
    assert!((opt - expected_opt).abs() < 1e-12, "opt={opt} != expected={expected_opt}");
}

#[test]
fn score_only_prefill_earns_no_generated_token_credit() {
    let mut s = super::tests::scheduler(2, 16, 0);
    s.configure_policy(PolicyConfig {
        output_token_value: 64.0,
        token_fairness: 0.0,
        ..Default::default()
    })
    .unwrap();
    s.scored_prefill_graphs(&[512]).unwrap();
    let mut graphs = super::tests::duration_graphs(2);
    let mut scored = graphs
        .iter()
        .find(|g| g.kind == GraphKind::Prefill && g.token_capacity == 512)
        .unwrap()
        .clone();
    scored.kind = GraphKind::ScoredPrefill;
    scored.name = "scored-512".into();
    scored.estimated_duration_ns = MS;
    graphs.push(scored);
    s.measured_graph_durations(&graphs).unwrap();

    let scored_prompt = |tokens, budget| RequestSpec {
        prompt_logprobs: true,
        ..super::tests::spec(tokens, budget)
    };
    let score_only = s.admit(scored_prompt(128, 0)).unwrap();
    let generating = s.admit(scored_prompt(96, 1)).unwrap();
    initialize(&mut s, score_only);
    initialize(&mut s, generating);

    // Both prompts finish in one millisecond. Only the shorter one earns 64 units for output.
    let plan = s.plan().unwrap();
    assert_eq!(plan.kind, GraphKind::ScoredPrefill);
    assert_eq!(plan.lanes[0].request, generating);
    let token_rate = |handle| s.service_rates(s.request(handle).unwrap()).0;
    assert_eq!(token_rate(score_only), Some(128.0));
    assert_eq!(token_rate(generating), Some(97.0));
}

#[test]
fn first_output_wait_pricing_is_inert_for_throughput_zero_decoders_and_score_only() {
    // 1. Throughput policy (`decode_age_price == 0.0`) leaves `first_output_value == 0.0`.
    let mut tp = interactive_engine(4, false);
    tp.configure_policy(PolicyConfig::throughput()).unwrap();
    let d = add(&mut tp, 1, 64, 1024);
    ready(&mut tp, &[d]);
    let p = add(&mut tp, 2, 204, 128);
    initialize(&mut tp, p);
    tp.advance_to(tp.now_ns + 500 * MS).unwrap();
    let (values, _, _) = tp.lane_values(0);
    assert_eq!(values[p.slot as usize].first_output_value, 0.0);

    // 2. Zero active decoders leaves `first_output_value == 0.0` even under balanced policy.
    let mut no_dec = interactive_engine(4, false);
    let p_only = add(&mut no_dec, 1, 204, 128);
    initialize(&mut no_dec, p_only);
    no_dec.advance_to(no_dec.now_ns + 500 * MS).unwrap();
    let (values, _, _) = no_dec.lane_values(0);
    assert_eq!(values[p_only.slot as usize].first_output_value, 0.0);

    // 3. Score-only `prompt_logprobs` (`max_new_tokens == 0`) leaves `first_output_value == 0.0`.
    let mut scored = interactive_engine(4, false);
    scored.scored_prefill_graphs(&[64, 128, 256, 512, 1024, 2048, 4096]).unwrap();
    let dec = add(&mut scored, 1, 64, 1024);
    ready(&mut scored, &[dec]);
    let score_only = scored
        .admit(RequestSpec {
            prompt: vec![7; 128],
            message_boundaries: vec![128],
            conditioning: vec![],
            max_new_tokens: 0,
            grammar_constrained: false,
            prompt_logprobs: true,
            prefill_only: false,
            growable_output: false,
            preserve_message_anchor: false,
            cache_write_policy: Default::default(),
        })
        .unwrap();
    initialize(&mut scored, score_only);
    scored.advance_to(scored.now_ns + 500 * MS).unwrap();
    let (values, _, _) = scored.lane_values(0);
    assert_eq!(values[score_only.slot as usize].first_output_value, 0.0);
}

#[test]
fn first_output_wait_scales_by_incumbent_decode_batch_and_chunk_fraction() {
    // Max decode batch is 2; admit 4 decoders (oversubscribed K=4 > B=2) to confirm
    // scaling uses `b_served * T_dec = 2 * T_dec`, not `K_total`.
    let mut s = interactive_engine(6, false);
    set_cost(&mut s, GraphKind::Decode, 1, 1, 10 * MS);
    set_cost(&mut s, GraphKind::Decode, 2, 1, 12 * MS);
    set_cost(&mut s, GraphKind::Decode, 4, 1, 40 * MS);
    let decoders: Vec<_> = (0..4).map(|i| add(&mut s, i + 1, 64, 1024)).collect();
    ready(&mut s, &decoders);
    let p = add(&mut s, 9, 512, 128);
    initialize(&mut s, p);
    let wait_start = s.request(p).unwrap().accounting.first_output_wait_ns;
    s.advance_to(wait_start + 200 * MS).unwrap();

    let (values, age_price, scale) = s.lane_values(0);
    let unscaled = values[p.slot as usize].first_output_value * scale.exp();
    // Fastest decode per-delivery round is B=2 at 12 ms (6 ms/delivery) -> b_served * T_dec = 24.0.
    // c_d = 0.1, age_ms = 200.0 -> expected = 0.1 * 24.0 * 200.0 = 480.0.
    assert!(
        (unscaled - 480.0).abs() < 1e-6,
        "expected unscaled first_output_value=480.0, got {unscaled}"
    );
    // Waiting prompt is not added to the common waiting-cost sum `age_price`.
    assert_eq!(values[p.slot as usize].age_price, 0.0);
    let expected_age_sum = decoders
        .iter()
        .map(|d| values[d.slot as usize].age_price)
        .sum::<f64>();
    assert!((age_price - expected_age_sum).abs() < 1e-12);

    // Partial chunk receives `work / initial_prefill` (128/512 = 0.25); finishing receives 1.0.
    let v = values[p.slot as usize];
    let base_partial = v.prefill_token * 128.0;
    let base_finish = v.prefill_token * 512.0 + v.output_token;
    assert!((v.prefill_within(128, 512, false) - (base_partial + 0.25 * v.first_output_value)).abs() < 1e-12);
    assert!((v.prefill_within(512, 512, true) - (base_finish + v.first_output_value)).abs() < 1e-12);
}

#[test]
fn forced_anchor_cut_preserves_first_output_wait_clock_without_exempting_service_price() {
    let mut s = interactive_engine(4, false);
    s.prefill_graphs(&[64, 128, 256, 512, 1024, 2048, 4096]).unwrap();
    // Permit the 202 + 2 interior anchor split explicitly so this test exercises
    // wait-clock preservation across a retained anchor cut.
    s.configure_policy(PolicyConfig {
        checkpoint_extra_work_fraction: 0.50,
        ..PolicyConfig::default()
    })
    .unwrap();
    set_cost(&mut s, GraphKind::Prefill, 1, 64, 5 * MS);
    set_cost(&mut s, GraphKind::Prefill, 1, 128, 7 * MS);
    set_cost(&mut s, GraphKind::Prefill, 1, 256, 10 * MS);
    set_cost(&mut s, GraphKind::Prefill, 1, 4096, 80 * MS);
    set_cost(&mut s, GraphKind::Snapshot, 1, 1, 1 * MS);

    let dec = add(&mut s, 1, 64, 1024);
    ready(&mut s, &[dec]);

    // Returning prompt with 204 tokens (fits in single P256) and interior anchor at 202.
    let handle = s
        .admit(RequestSpec {
            prompt: vec![42; 204],
            message_boundaries: vec![202],
            conditioning: vec![],
            max_new_tokens: 64,
            grammar_constrained: false,
            prompt_logprobs: false,
            prefill_only: false,
            growable_output: false,
            preserve_message_anchor: false,
            cache_write_policy: Default::default(),
        })
        .unwrap();
    let arrival_ns = s.now_ns;
    initialize(&mut s, handle);
    s.advance_to(arrival_ns + 100 * MS).unwrap();

    // Run first prefill chunk stopped at the armed RetentionRole::Anchor (202).
    let plan = s.phase_plan(GraphKind::Prefill, Some(handle));
    assert_eq!(plan.lanes[0].tokens, 202);
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&plan, fence).unwrap();
    assert_eq!(
        s.request(handle).unwrap().checkpoint_capture.map(|c| (c.role, c.endpoint)),
        Some((RetentionRole::Anchor, 202))
    );
    s.advance_to(s.now_ns + 10 * MS).unwrap();
    let records = completion_records(&s, &plan, fence, 0);
    s.complete(fence, &records, gpu_time(10 * MS)).unwrap();

    let req = s.request(handle).unwrap();
    // Wait clock preserved across forced anchor cut, while ServicePrice is still charged truthfully.
    assert_eq!(req.accounting.first_output_wait_ns, arrival_ns);
    assert!(req.accounting.last_progress_ns > arrival_ns);
    assert!(req.accounting.service.tokens.is_some());
    assert_eq!(req.phase, RequestPhase::Snapshot);

    // Executing the Snapshot preserves the wait clock for the 2-token tail.
    let snap = s.phase_plan(GraphKind::Snapshot, Some(handle));
    let snap_fence = Fence(s.submitted.0 + 1);
    s.commit(&snap, snap_fence).unwrap();
    s.advance_to(s.now_ns + 1 * MS).unwrap();
    let snap_records = completion_records(&s, &snap, snap_fence, 0);
    s.complete(snap_fence, &snap_records, gpu_time(1 * MS)).unwrap();
    assert_eq!(s.request(handle).unwrap().accounting.first_output_wait_ns, arrival_ns);

    // By contrast, a multi-chunk prompt exceeding max capacity (5120 > 4096) resets wait clock.
    let long = s
        .admit(RequestSpec {
            prompt: vec![99; 5120],
            message_boundaries: vec![4096, 5120],
            conditioning: vec![],
            max_new_tokens: 64,
            grammar_constrained: false,
            prompt_logprobs: false,
            prefill_only: false,
            growable_output: false,
            preserve_message_anchor: false,
            cache_write_policy: Default::default(),
        })
        .unwrap();
    let long_arrival = s.now_ns;
    initialize(&mut s, long);
    let chunk = s.phase_plan(GraphKind::Prefill, Some(long));
    assert!(chunk.lanes[0].tokens > 0 && chunk.lanes[0].tokens < 5120);
    let chunk_fence = Fence(s.submitted.0 + 1);
    s.commit(&chunk, chunk_fence).unwrap();
    s.advance_to(long_arrival + 50 * MS).unwrap();
    let chunk_records = completion_records(&s, &chunk, chunk_fence, 0);
    s.complete(chunk_fence, &chunk_records, gpu_time(80 * MS)).unwrap();
    assert_eq!(
        s.request(long).unwrap().accounting.first_output_wait_ns,
        s.now_ns
    );
}

#[test]
fn readmitted_first_output_wait_clamps_to_last_output_not_stale_arrival() {
    let mut s = interactive_engine(4, false);
    let dec = add(&mut s, 1, 64, 1024);
    ready(&mut s, &[dec]);
    s.advance_to(s.now_ns + 10_000 * MS).unwrap();
    let now = s.now_ns;
    let handle = add(&mut s, 2, 128, 64);
    // Original request arrived 5 s ago, but last emitted output only 40 ms ago before preemption.
    s.set_arrival(handle, now - 5_000 * MS, Some(now - 40 * MS)).unwrap();
    initialize(&mut s, handle);
    assert_eq!(s.request(handle).unwrap().accounting.arrival_ns, now - 5_000 * MS);
    assert_eq!(s.request(handle).unwrap().accounting.first_output_wait_ns, now - 40 * MS);
}

#[test]
fn first_output_wait_large_finite_decode_age_price_avoids_overflow_and_nan() {
    let mut s = interactive_engine(4, false);
    s.configure_policy(PolicyConfig {
        decode_age_price: 1e305,
        ..Default::default()
    })
    .unwrap();
    set_cost(&mut s, GraphKind::Decode, 1, 1, 10 * MS);
    let dec = add(&mut s, 1, 64, 1024);
    ready(&mut s, &[dec]);
    let p = add(&mut s, 2, 128, 64);
    initialize(&mut s, p);

    // Zero waiting age with huge finite decode_age_price must be exact 0.0 (never inf * 0.0 = NaN).
    let (values, _, _) = s.lane_values(0);
    assert_eq!(values[p.slot as usize].first_output_value, 0.0);

    // Advance service history so log-scale is large enough for `decode_age_price * unit` to stay
    // finite while unscaled `decode_age_price * batch_ms * age_ms` would overflow to +inf.
    for _ in 0..4 {
        let plan = s.phase_plan(GraphKind::Decode, Some(dec));
        let fence = Fence(s.submitted.0 + 1);
        s.commit(&plan, fence).unwrap();
        s.advance_to(s.now_ns + 500 * MS).unwrap();
        let records = completion_records(&s, &plan, fence, 1);
        s.complete(fence, &records, gpu_time(500 * MS)).unwrap();
    }
    let (values, _, scale) = s.lane_values(0);
    assert!(scale > 15.0, "expected large log-scale after stall, got {scale}");
    let fov = values[p.slot as usize].first_output_value;
    assert!(
        fov.is_finite() && fov > 0.0,
        "expected finite positive first_output_value under large decode_age_price, got {fov}"
    );
}

#[test]
fn first_output_wait_excludes_mixed_graphs_and_respects_packed_speculative_feasibility() {
    // 1. Mixed graphs must not enter the incumbent pure-decode reference `b_served * T_dec`.
    let mut m = mixed_engine(4, false, &[(4, 1, 256, 4 * MS)]);
    set_cost(&mut m, GraphKind::Decode, 1, 1, 15 * MS);
    set_cost(&mut m, GraphKind::Decode, 2, 1, 20 * MS);
    set_cost(&mut m, GraphKind::Decode, 4, 1, 50 * MS);
    let d1 = add(&mut m, 1, 64, 1024);
    let d2 = add(&mut m, 2, 64, 1024);
    ready(&mut m, &[d1, d2]);
    let p = add(&mut m, 3, 128, 64);
    initialize(&mut m, p);
    let wait_start = m.request(p).unwrap().accounting.first_output_wait_ns;
    m.advance_to(wait_start + 100 * MS).unwrap();
    let (values, _, scale) = m.lane_values(0);
    let unscaled = values[p.slot as usize].first_output_value * scale.exp();
    // Pure Decode B=2 at 20 ms gives b_served * T_dec = 40.0 (not Mixed B=4 at 4 ms -> 8.0).
    // Expected: 0.1 * 40.0 * 100.0 = 400.0.
    assert!(
        (unscaled - 400.0).abs() < 1e-6,
        "expected pure-decode first_output_value=400.0 (excluding Mixed), got {unscaled}"
    );

    // 2. Fixed-width packed speculative feasibility: three lanes each needing 4 tokens fit
    // individually in packed tokens=5, but only 1 lane fits simultaneously in tokens=5.
    let mut packed = fixed_host_round_engine(4, 5);
    let mut graphs = super::tests::duration_graphs(4);
    graphs.retain(|g| g.kind != GraphKind::Speculative);
    for (handle, tokens, duration_ns) in [(701, 5, 10 * MS), (702, 32, 20 * MS)] {
        graphs.push(crate::execution::GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
            tuned_bindings: vec![],
            confidence_width: 0,
            name: format!("spec-b4-w8-t{tokens}"),
            kind: GraphKind::Speculative,
            sampling_mode: SamplingMode::General,
            draft_tokens: 7,
            handle,
            batch_capacity: 4,
            token_capacity: 8,
            packed_token_capacity: tokens,
            prefill_capacity: 0,
            estimated_duration_ns: duration_ns,
            input_bindings: vec![],
        });
    }
    packed.measured_graph_durations(&graphs).unwrap();
    let _dec = fixed_host_requests(&mut packed, &[4, 4, 4]);
    let mut rates = [None; REQUEST_LANES];
    for (slot, entry) in packed.slots.iter().enumerate() {
        rates[slot] = entry.request.as_ref().and_then(|r| packed.service_rates(r).1);
    }
    let (_, batch_ms) = packed.delivery_references_and_decode_batch(&rates);
    // In tokens=5 (10 ms), only 1 lane of length 4 fits -> 10 ms/delivery.
    // In tokens=32 (20 ms), all 3 lanes fit -> 20/3 = 6.67 ms/delivery -> b_served * T_dec = 60 ms.
    assert!(
        (batch_ms - 60.0).abs() < 1e-6,
        "expected full packed shape to win with b_served * T_dec = 60.0, got {batch_ms}"
    );

    // 3. Slot-order invariance under heterogeneous fixed-width verification lengths ([8, 2, 3] vs [3, 2, 8]).
    let measure_order = |tails: &[u32]| {
        let mut s = fixed_host_round_engine(4, 5);
        let handles = fixed_host_requests(&mut s, tails);
        let mut rates = [None; REQUEST_LANES];
        for (slot, entry) in s.slots.iter().enumerate() {
            rates[slot] = entry.request.as_ref().and_then(|r| s.service_rates(r).1);
        }
        let (refs, batch_ms) = s.delivery_references_and_decode_batch(&rates);
        let by_tail: Vec<_> = tails
            .iter()
            .zip(handles.iter())
            .map(|(&t, h)| (t, refs[h.slot as usize]))
            .collect();
        (by_tail, batch_ms)
    };
    let (fwd, fwd_batch) = measure_order(&[8, 2, 3]);
    let (rev, rev_batch) = measure_order(&[3, 2, 8]);
    assert_eq!(fwd_batch, rev_batch, "incumbent_decode_batch_ms must be slot-order invariant");
    for &(tail, ref_fwd) in &fwd {
        let ref_rev = rev.iter().find(|&&(t, _)| t == tail).unwrap().1;
        assert_eq!(ref_fwd, ref_rev, "DeliveryReference for tail={tail} must be slot-order invariant");
    }
    // In tokens=5 (1 ms), tails 2 and 3 fit together (2 lanes -> 0.5 ms/del), so b_served * T_dec = 2.0 ms.
    assert!((fwd_batch - 2.0).abs() < 1e-6, "expected b_served * T_dec = 2.0, got {fwd_batch}");
}

#[test]
fn anchor_wait_preservation_at_bucket_capacity_and_reset_on_message_cut() {
    let mut s = interactive_engine(4, false);
    s.prefill_graphs(&[64, 128, 256, 512, 1024, 2048, 4096]).unwrap();
    s.configure_policy(PolicyConfig {
        checkpoint_extra_work_fraction: 0.8,
        ..Default::default()
    })
    .unwrap();
    set_cost(&mut s, GraphKind::Prefill, 1, 64, 5 * MS);
    set_cost(&mut s, GraphKind::Prefill, 1, 128, 7 * MS);
    set_cost(&mut s, GraphKind::Prefill, 1, 256, 12 * MS);
    set_cost(&mut s, GraphKind::Prefill, 1, 512, 24 * MS);
    set_cost(&mut s, GraphKind::Prefill, 1, 4096, 80 * MS);
    set_cost(&mut s, GraphKind::Snapshot, 1, 1, 1 * MS);

    // 1. Anchor endpoint == selected chunk capacity (128): anchor caps P256 to 128 tokens,
    // so scheduler picks P128 (token_capacity == prefill == 128) and preserves wait clock.
    let anchor_eq = s
        .admit(RequestSpec {
            prompt: vec![11; 204],
            message_boundaries: vec![128],
            conditioning: vec![],
            max_new_tokens: 64,
            grammar_constrained: false,
            prompt_logprobs: false,
            prefill_only: false,
            growable_output: false,
            preserve_message_anchor: false,
            cache_write_policy: Default::default(),
        })
        .unwrap();
    let arrival_a = s.now_ns;
    initialize(&mut s, anchor_eq);
    s.advance_to(arrival_a + 100 * MS).unwrap();
    let plan_a = s.phase_plan(GraphKind::Prefill, Some(anchor_eq));
    assert_eq!(plan_a.token_capacity, 128);
    assert_eq!(plan_a.lanes[0].tokens, 128);
    let fence_a = Fence(s.submitted.0 + 1);
    s.commit(&plan_a, fence_a).unwrap();
    assert_eq!(
        s.request(anchor_eq).unwrap().checkpoint_capture.map(|c| (c.role, c.endpoint)),
        Some((RetentionRole::Anchor, 128))
    );
    s.advance_to(s.now_ns + 7 * MS).unwrap();
    let records_a = completion_records(&s, &plan_a, fence_a, 0);
    s.complete(fence_a, &records_a, gpu_time(7 * MS)).unwrap();
    assert_eq!(
        s.request(anchor_eq).unwrap().accounting.first_output_wait_ns,
        arrival_a
    );

    // 2. Non-anchor RetentionRole::Message cut (128 < anchor 202) resets first_output_wait_ns.
    let msg_cut = s
        .admit(RequestSpec {
            prompt: vec![22; 204],
            message_boundaries: vec![128, 202],
            conditioning: vec![],
            max_new_tokens: 64,
            grammar_constrained: false,
            prompt_logprobs: false,
            prefill_only: false,
            growable_output: false,
            preserve_message_anchor: false,
            cache_write_policy: Default::default(),
        })
        .unwrap();
    let arrival_m = s.now_ns;
    initialize(&mut s, msg_cut);
    s.advance_to(arrival_m + 100 * MS).unwrap();
    let plan_m = s.phase_plan(GraphKind::Prefill, Some(msg_cut));
    assert_eq!(plan_m.lanes[0].tokens, 128);
    let fence_m = Fence(s.submitted.0 + 1);
    s.commit(&plan_m, fence_m).unwrap();
    assert_eq!(
        s.request(msg_cut).unwrap().checkpoint_capture.map(|c| (c.role, c.endpoint)),
        Some((RetentionRole::Message, 128))
    );
    s.advance_to(s.now_ns + 7 * MS).unwrap();
    let records_m = completion_records(&s, &plan_m, fence_m, 0);
    s.complete(fence_m, &records_m, gpu_time(7 * MS)).unwrap();
    assert_eq!(
        s.request(msg_cut).unwrap().accounting.first_output_wait_ns,
        s.now_ns
    );
}

#[test]
fn first_output_wait_projects_across_pipelined_prefill_submission() {
    let mut s = interactive_engine(4, false);
    s.prefill_graphs(&[64, 128, 256, 512, 1024, 2048, 4096]).unwrap();
    set_cost(&mut s, GraphKind::Prefill, 1, 4096, 20 * MS);
    set_cost(&mut s, GraphKind::Decode, 1, 1, 10 * MS);

    let dec = add(&mut s, 1, 64, 1024);
    ready(&mut s, &[dec]);
    let p = add(&mut s, 2, 5120, 64);
    initialize(&mut s, p);
    s.advance_to(s.now_ns + 500 * MS).unwrap();

    // Before queueing, the waiting prompt has positive first-output waiting credit.
    let (before, _, _) = s.lane_values(0);
    assert!(before[p.slot as usize].first_output_value > 0.0);

    // Queue the first 4096-token prefill chunk (expected to finish at now + 20 ms).
    let chunk = s.phase_plan(GraphKind::Prefill, Some(p));
    assert_eq!(chunk.lanes[0].tokens, 4096);
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&chunk, fence).unwrap();

    // Projecting the second pipelined frame at `window_ns = 20 ms` sees `wait_start`
    // advanced to the queued prefill's `expected_finish_ns`, so projected wait age is 0.
    let (projected, _, _) = s.lane_values(20 * MS);
    assert_eq!(projected[p.slot as usize].first_output_value, 0.0);
}

#[test]
fn terminal_prefill_clearing_deferred_state_at_interior_anchor_preserves_wait() {
    let mut s = engine_with_terminal_prefill(&[256, 512]);
    s.configure_policy(PolicyConfig {
        checkpoint_extra_work_fraction: 0.5,
        ..Default::default()
    })
    .unwrap();
    set_cost(&mut s, GraphKind::Snapshot, 1, 1, 1 * MS);

    // 768-token prompt with interior Anchor at 700:
    // Chunk 0 (0..512) runs non-terminal Prefill(512) and sets `deferred_prefill = true`.
    // Chunk 1 (512..700) runs TerminalPrefill(256) stopped at the armed Anchor (700) on a
    // remaining suffix (256 tokens) that otherwise fits in one TerminalPrefill(256).
    let handle = s
        .admit(RequestSpec {
            prompt: vec![7; 768],
            message_boundaries: vec![700],
            conditioning: vec![],
            max_new_tokens: 16,
            grammar_constrained: false,
            prompt_logprobs: false,
            prefill_only: false,
            growable_output: false,
            preserve_message_anchor: false,
            cache_write_policy: Default::default(),
        })
        .unwrap();
    initialize(&mut s, handle);

    let chunk0 = s.plan().unwrap();
    assert_eq!((chunk0.kind, chunk0.token_capacity, chunk0.lanes[0].tokens), (GraphKind::Prefill, 512, 512));
    let fence0 = Fence(s.submitted.0 + 1);
    s.commit(&chunk0, fence0).unwrap();
    assert!(s.request(handle).unwrap().deferred_prefill);
    s.advance_to(s.now_ns + 10 * MS).unwrap();
    let rec0 = completion_records(&s, &chunk0, fence0, 0);
    s.complete(fence0, &rec0, gpu_time(10 * MS)).unwrap();
    let wait_after_chunk0 = s.request(handle).unwrap().accounting.first_output_wait_ns;
    assert_eq!(wait_after_chunk0, s.now_ns);
    assert!(s.request(handle).unwrap().deferred_prefill);

    // Wait 100 ms before running TerminalPrefill(256) stopped at interior Anchor 700.
    s.advance_to(wait_after_chunk0 + 100 * MS).unwrap();
    let chunk1 = s.plan().unwrap();
    assert_eq!(
        (chunk1.kind, chunk1.token_capacity, chunk1.lanes[0].tokens),
        (GraphKind::TerminalPrefill, 256, 188)
    );
    let fence1 = Fence(s.submitted.0 + 1);
    s.commit(&chunk1, fence1).unwrap();
    assert_eq!(
        s.request(handle).unwrap().checkpoint_capture.map(|c| (c.role, c.endpoint)),
        Some((RetentionRole::Anchor, 700))
    );
    s.advance_to(s.now_ns + 12 * MS).unwrap();
    let rec1 = completion_records(&s, &chunk1, fence1, 0);
    s.complete(fence1, &rec1, gpu_time(12 * MS)).unwrap();

    let req = s.request(handle).unwrap();
    assert!(!req.deferred_prefill, "TerminalPrefill completion must clear deferred_prefill");
    assert_eq!(req.phase, RequestPhase::Snapshot);
    assert_eq!(
        req.accounting.first_output_wait_ns, wait_after_chunk0,
        "TerminalPrefill clearing deferred_prefill at interior Anchor must preserve wait clock"
    );
}

#[test]
fn nonterminal_prefill_drains_with_age_priced_decoders_but_pipelines_for_throughput() {
    let mut s = interactive_engine(2, false);
    let decoder = add(&mut s, 1, 64, 128);
    ready(&mut s, &[decoder]);
    let prefill = add(&mut s, 2, 32768, 128);
    initialize(&mut s, prefill);
    let plan = s.phase_plan(GraphKind::Prefill, Some(prefill));
    assert_eq!((plan.kind, plan.token_capacity), (GraphKind::Prefill, 4096));
    assert!(s.plan_requires_feedback(&plan));
    assert!(s.plan_requires_empty_queue(&plan));
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&plan, fence).unwrap();
    assert!(s.plan().is_none(), "all streams must re-compete after prefill completes");
    let decode = s.phase_plan(GraphKind::Decode, Some(decoder));
    assert!(s.commit(&decode, Fence(fence.0 + 1)).is_err());
    complete(&mut s, &plan, fence, 0, false);

    // Under throughput policy (decode_age_price == 0), nonterminal prefill still pipelines
    // two deep even alongside an active decoder.
    let mut tp = interactive_engine(2, false);
    tp.configure_policy(PolicyConfig::throughput()).unwrap();
    let d = add(&mut tp, 1, 64, 128);
    ready(&mut tp, &[d]);
    let p = add(&mut tp, 2, 32768, 128);
    initialize(&mut tp, p);
    let p1 = tp.phase_plan(GraphKind::Prefill, Some(p));
    assert!(!tp.plan_requires_feedback(&p1));
    let f1 = Fence(tp.submitted.0 + 1);
    tp.commit(&p1, f1).unwrap();
    let p2 = tp.phase_plan(GraphKind::Prefill, Some(p));
    assert!(!tp.plan_requires_feedback(&p2));
    let f2 = Fence(f1.0 + 1);
    tp.commit(&p2, f2).unwrap();
    complete(&mut tp, &p1, f1, 0, false);
    complete(&mut tp, &p2, f2, 0, false);
}

#[test]
fn gb10_prefill_storm_unblocks_smaller_prefill_chunks_and_eliminates_one_second_stalls() {
    use crate::execution::GraphDescriptor;
    // Cold-start 16K TerminalPrefill catalog modeled after 4x GB10 measured timings:
    // Prefill(128..16384), TerminalPrefill(256..16384), Decode(B=1..16).
    let caps = [128usize, 256, 512, 1024, 2048, 4096, 6144, 8192, 10240, 12288, 14336, 16384];
    let term_caps = [256usize, 512, 1024, 2048, 4096, 6144, 8192, 10240, 12288, 14336, 16384];
    let prefill_ns = |cap: usize| -> u64 {
        let ms = match cap {
            128 => 45,
            256 => 65,
            512 => 98,
            1024 => 150,
            2048 => 227,
            4096 => 380,
            6144 => 534,
            8192 => 687,
            10240 => 841,
            12288 => 995,
            14336 => 1148,
            16384 => 1302,
            _ => 1302,
        };
        ms * MS
    };
    let terminal_ns = |cap: usize| prefill_ns(cap) + 12 * MS;
    let decode_ns = |batch: usize| -> u64 {
        let ms = match batch {
            1 => 28,
            2 => 36,
            4 => 49,
            8 => 72,
            12 => 94,
            16 => 108,
            _ => 108,
        };
        ms * MS
    };

    let mut s = RequestScheduler::new(
        [1; 32],
        SchedulerLimits {
            max_active: 16,
            request_slots: 16,
            max_sequence_tokens: 65_536,
            prefill_chunk_size: 16_384,
            pages: 16_384,
            snapshots: 256,
        },
        SchedulerCapabilities {
            completion_token_capacity: 1,
            vocabulary: 1024,
            page_tokens: 128,
            vision: crate::model::VisionCapabilities::disabled(),
            extra_features_per_image: 0,
            draft_pages_per_request: 0,
            completion_inputs: vec![],
            async_grammar_graphs: vec![],
            speculative_allocations: vec![],
            state_rows_per_request: None,
            core_parameters: vec![],
        },
    )
    .unwrap();
    s.prefill_graphs(&caps).unwrap();
    s.terminal_prefill_graphs(&term_caps).unwrap();
    let mut graphs = vec![
        GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
            name: "init-16".into(),
            kind: GraphKind::Init,
            sampling_mode: SamplingMode::General,
            confidence_width: 0,
            draft_tokens: 0,
            handle: 1,
            batch_capacity: 16,
            token_capacity: 1,
            packed_token_capacity: 0,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
        },
        GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
            name: "snap-16".into(),
            kind: GraphKind::Snapshot,
            sampling_mode: SamplingMode::General,
            confidence_width: 0,
            draft_tokens: 0,
            handle: 2,
            batch_capacity: 16,
            token_capacity: 1,
            packed_token_capacity: 0,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
        },
    ];
    for &b in &[1usize, 2, 4, 8, 12, 16] {
        graphs.push(GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
            name: format!("decode-{b}"),
            kind: GraphKind::Decode,
            sampling_mode: SamplingMode::General,
            confidence_width: 0,
            draft_tokens: 0,
            handle: 10 + b,
            batch_capacity: b,
            token_capacity: 1,
            packed_token_capacity: 0,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
        });
    }
    for &c in &caps {
        graphs.push(GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
            name: format!("prefill-{c}"),
            kind: GraphKind::Prefill,
            sampling_mode: SamplingMode::General,
            confidence_width: 0,
            draft_tokens: 0,
            handle: 100 + c,
            batch_capacity: 1,
            token_capacity: c,
            packed_token_capacity: 0,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
        });
    }
    for &c in &term_caps {
        graphs.push(GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
            name: format!("terminal-prefill-{c}"),
            kind: GraphKind::TerminalPrefill,
            sampling_mode: SamplingMode::General,
            confidence_width: 0,
            draft_tokens: 0,
            handle: 1000 + c,
            batch_capacity: 1,
            token_capacity: c,
            packed_token_capacity: 0,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
        });
    }
    // Start completely cold (all estimated_duration_ns == 0) except Init/Snapshot/Decode/Prefill(16384),
    // matching the state right after a single cold long prompt has measured Prefill(16384).
    s.graph_durations(&graphs).unwrap();
    set_cost(&mut s, GraphKind::Init, 16, 1, MS);
    set_cost(&mut s, GraphKind::Snapshot, 16, 1, 2 * MS);
    for &b in &[1usize, 2, 4, 8, 12, 16] {
        set_cost(&mut s, GraphKind::Decode, b, 1, decode_ns(b));
    }
    set_cost(&mut s, GraphKind::Prefill, 1, 16384, prefill_ns(16384));

    // Admit 12 active decoders and 2 heavy 28K cold prompts (Prefill(256..14336) and
    // TerminalPrefill(256..16384) are ALL still unmeasured!).
    let mut decoders = Vec::new();
    for i in 0..12u32 {
        let h = add(&mut s, 10 + i, 512, 256);
        decoders.push(h);
    }
    ready(&mut s, &decoders);
    let now = s.now_ns;
    for &h in &decoders {
        let r = s.request_mut(h).unwrap();
        r.accounting.last_output_ns = Some(now);
    }
    let heavy0 = add(&mut s, 100, 28_000, 32);
    let heavy1 = add(&mut s, 101, 24_000, 32);
    initialize(&mut s, heavy0);
    initialize(&mut s, heavy1);

    let mut post_warmup_prefill_caps = Vec::new();
    let mut max_decode_gap_ns = 0u64;
    let mut last_decode_ns = [s.now_ns; 12];
    let mut steps = 0usize;
    while (s.request(heavy0).is_ok_and(|r| r.phase == RequestPhase::Prefill)
        || s.request(heavy1).is_ok_and(|r| r.phase == RequestPhase::Prefill))
        && steps < 600
    {
        steps += 1;
        let plan = s.plan().unwrap();
        if plan.kind == GraphKind::Prefill {
            assert!(s.plan_requires_feedback(&plan));
            assert!(s.plan_requires_empty_queue(&plan));
        }
        // Deferred prefill invariant: Prefill(128) must never execute while deferred_prefill is set.
        if plan.kind == GraphKind::Prefill && plan.token_capacity == 128 {
            let req = s.request(plan.lanes[0].request).unwrap();
            assert!(!req.deferred_prefill, "Prefill(128) must not run while deferred_prefill is set");
        }
        let dur_ns = match plan.kind {
            GraphKind::Prefill => prefill_ns(plan.token_capacity),
            GraphKind::TerminalPrefill => terminal_ns(plan.token_capacity),
            GraphKind::Decode => decode_ns(plan.batch_capacity),
            GraphKind::Snapshot => 2 * MS,
            _ => MS,
        };
        if plan.kind.is_prefill() {
            post_warmup_prefill_caps.push((plan.kind, plan.token_capacity));
        }
        let fence = Fence(s.submitted.0 + 1);
        s.commit(&plan, fence).unwrap();
        s.advance_to(s.now_ns + dur_ns).unwrap();
        let emitted = if plan.kind.is_prefill() {
            let lane = &plan.lanes[0];
            let req = s.request(lane.request).unwrap();
            usize::from(lane.start_position + lane.tokens as u64 == req.prompt_tokens as u64)
        } else if plan.kind == GraphKind::Decode {
            1
        } else {
            0
        };
        complete_timed(&mut s, &plan, fence, emitted, false, gpu_time(dur_ns));
        if plan.kind == GraphKind::Decode {
            for lane in &plan.lanes {
                s.published_output(lane.request, fence).unwrap();
                if let Some(pos) = decoders.iter().position(|&h| h == lane.request) {
                    max_decode_gap_ns = max_decode_gap_ns.max(s.now_ns - last_decode_ns[pos]);
                    last_decode_ns[pos] = s.now_ns;
                }
            }
        }
    }
    assert!(!s.request(heavy0).is_ok_and(|r| r.phase == RequestPhase::Prefill));
    assert!(!s.request(heavy1).is_ok_and(|r| r.phase == RequestPhase::Prefill));
    assert!(!s.request(heavy0).is_ok_and(|r| r.deferred_prefill));
    assert!(!s.request(heavy1).is_ok_and(|r| r.deferred_prefill));
    // Must discover and use smaller prefill capacities rather than locking onto 16384/14336.
    assert!(
        post_warmup_prefill_caps.iter().any(|&(k, cap)| k == GraphKind::Prefill && cap <= 4096),
        "expected smaller non-terminal prefill chunks under 12 active decoders: {post_warmup_prefill_caps:?}"
    );
    assert!(
        post_warmup_prefill_caps.iter().all(|&(_, cap)| cap <= 8192),
        "unexpected >8K prefill stall under 12 active decoders: {post_warmup_prefill_caps:?}"
    );
    assert!(
        max_decode_gap_ns < 1000 * MS,
        "max decode gap must stay below 1000 ms (got {} ms); prefills={post_warmup_prefill_caps:?}",
        max_decode_gap_ns / MS
    );
}

#[test]
fn continuation_candidate_excludes_oversized_padded_unmeasured_prefill() {
    use crate::execution::GraphDescriptor;

    let caps = [128usize, 256, 512, 1024, 2048, 4096, 8192, 16384];
    let term_caps = [256usize, 512, 1024, 2048, 4096, 8192, 16384];
    let build = |measure_sibling_8k: bool| -> f64 {
        let mut s = RequestScheduler::new(
            [2; 32],
            SchedulerLimits {
                max_active: 4,
                request_slots: 4,
                max_sequence_tokens: 32_768,
                prefill_chunk_size: 16_384,
                pages: 4_096,
                snapshots: 64,
            },
            SchedulerCapabilities {
                completion_token_capacity: 1,
                vocabulary: 1024,
                page_tokens: 128,
                vision: crate::model::VisionCapabilities::disabled(),
                extra_features_per_image: 0,
                draft_pages_per_request: 0,
                completion_inputs: vec![],
                async_grammar_graphs: vec![],
                speculative_allocations: vec![],
                state_rows_per_request: None,
                core_parameters: vec![],
            },
        )
        .unwrap();
        s.prefill_graphs(&caps).unwrap();
        s.terminal_prefill_graphs(&term_caps).unwrap();
        let make = |name: String, kind: GraphKind, batch: usize, cap: usize, handle: usize| {
            GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
                name,
                kind,
                sampling_mode: SamplingMode::General,
                confidence_width: 0,
                draft_tokens: 0,
                handle,
                batch_capacity: batch,
                token_capacity: cap,
                packed_token_capacity: 0,
                prefill_capacity: 0,
                estimated_duration_ns: 0,
                input_bindings: vec![],
                tuned_bindings: vec![],
            }
        };
        let mut graphs = vec![
            make("init-1".into(), GraphKind::Init, 1, 1, 1),
            make("decode-1".into(), GraphKind::Decode, 1, 1, 2),
            make("snap-1".into(), GraphKind::Snapshot, 1, 1, 3),
        ];
        for (i, &c) in caps.iter().enumerate() {
            graphs.push(make(format!("p-{c}"), GraphKind::Prefill, 1, c, 100 + i));
        }
        for (i, &c) in term_caps.iter().enumerate() {
            graphs.push(make(format!("t-{c}"), GraphKind::TerminalPrefill, 1, c, 200 + i));
        }
        s.measured_graph_durations(&graphs).unwrap();
        set_cost(&mut s, GraphKind::Init, 1, 1, MS);
        set_cost(&mut s, GraphKind::Decode, 1, 1, 18 * MS);
        set_cost(&mut s, GraphKind::Snapshot, 1, 1, 2 * MS);
        set_cost(&mut s, GraphKind::TerminalPrefill, 1, 1024, 400 * MS);
        if measure_sibling_8k {
            set_cost(&mut s, GraphKind::Prefill, 1, 8192, 100 * MS);
        }

        let decoder = add(&mut s, 1, 256, 128);
        ready(&mut s, &[decoder]);
        let prompt = add(&mut s, 2, 800, 64);
        let init_plan = s.phase_plan(GraphKind::Init, Some(prompt));
        assert_eq!(init_plan.kind, GraphKind::Init);
        init_plan.selection_value_rate()
    };

    let without_oversized_sibling = build(false);
    let with_oversized_sibling = build(true);
    assert_eq!(
        with_oversized_sibling.to_bits(),
        without_oversized_sibling.to_bits(),
        "oversized unmeasured TerminalPrefill(8192) above nat_fit=1024 must not inflate Init continuation score"
    );
}

#[test]
fn resize_prefill_caps_age_priced_chunk_when_checkpoint_cut_drops() {
    use crate::execution::GraphDescriptor;

    let caps = [128usize, 256, 512, 1024, 2048, 4096, 8192, 16384];
    let term_caps = [256usize, 512, 1024, 2048, 4096, 8192, 16384];
    let mut s = RequestScheduler::new(
        [3; 32],
        SchedulerLimits {
            max_active: 4,
            request_slots: 4,
            max_sequence_tokens: 32_768,
            prefill_chunk_size: 16_384,
            pages: 4_096,
            snapshots: 2,
        },
        SchedulerCapabilities {
            completion_token_capacity: 1,
            vocabulary: 1024,
            page_tokens: 128,
            vision: crate::model::VisionCapabilities::disabled(),
            extra_features_per_image: 0,
            draft_pages_per_request: 0,
            completion_inputs: vec![],
            async_grammar_graphs: vec![],
            speculative_allocations: vec![],
            state_rows_per_request: None,
            core_parameters: vec![],
        },
    )
    .unwrap();
    s.prefill_graphs(&caps).unwrap();
    s.terminal_prefill_graphs(&term_caps).unwrap();
    let make = |name: String, kind: GraphKind, batch: usize, cap: usize, handle: usize| {
        GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
            name,
            kind,
            sampling_mode: SamplingMode::General,
            confidence_width: 0,
            draft_tokens: 0,
            handle,
            batch_capacity: batch,
            token_capacity: cap,
            packed_token_capacity: 0,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
        }
    };
    let mut graphs = vec![
        make("init-1".into(), GraphKind::Init, 1, 1, 1),
        make("decode-1".into(), GraphKind::Decode, 1, 1, 2),
        make("snap-1".into(), GraphKind::Snapshot, 1, 1, 3),
    ];
    for (i, &c) in caps.iter().enumerate() {
        graphs.push(make(format!("p-{c}"), GraphKind::Prefill, 1, c, 100 + i));
    }
    for (i, &c) in term_caps.iter().enumerate() {
        graphs.push(make(format!("t-{c}"), GraphKind::TerminalPrefill, 1, c, 200 + i));
    }
    s.measured_graph_durations(&graphs).unwrap();
    set_cost(&mut s, GraphKind::Init, 1, 1, MS);
    set_cost(&mut s, GraphKind::Decode, 1, 1, 28 * MS);
    set_cost(&mut s, GraphKind::Snapshot, 1, 1, 2 * MS);
    for &c in &caps {
        let ms = match c {
            128 => 45,
            256 => 65,
            512 => 98,
            1024 => 150,
            2048 => 227,
            4096 => 380,
            8192 => 687,
            _ => 1302,
        };
        set_cost(&mut s, GraphKind::Prefill, 1, c, ms * MS);
    }
    for &c in &term_caps {
        let ms = match c {
            256 => 77,
            512 => 110,
            1024 => 162,
            2048 => 239,
            4096 => 392,
            8192 => 699,
            _ => 1314,
        };
        set_cost(&mut s, GraphKind::TerminalPrefill, 1, c, ms * MS);
    }

    let decoder = add(&mut s, 1, 256, 128);
    ready(&mut s, &[decoder]);
    let heavy = add(&mut s, 2, 24_000, 64);
    s.request_mut(heavy).unwrap().message_boundaries = vec![2048, 24_000];
    initialize(&mut s, heavy);
    // Exhaust free snapshots so checkpoint_cut returns None when available_plan resolves the cut.
    s.free_snapshots.clear();
    let (values, age_price, scale) = s.lane_values(s.window_remaining().unwrap());
    assert!(age_price > 0.0);
    let slot = heavy.slot as usize;
    let candidate = Candidate {
        host_lengths: None,
        draft_tokens: 0,
        packed_token_capacity: 0,
        kind: GraphKind::TerminalPrefill,
        mask: 1u64 << slot,
        batch: 1,
        capacity: 2048,
        prefill_capacity: 0,
        prefill_slot: None,
        work: 2048,
        duration_ns: 239 * MS,
        rate: ValueRate::new(239 * MS, 1.0, age_price),
        feedback: true,
        cold_seed_prefill: false,
    };
    let plan = s
        .available_plan(candidate, &values, age_price, scale, PlanOrigin::Ordinary)
        .unwrap();
    assert_eq!(plan.kind, GraphKind::Prefill);
    assert!(
        plan.token_capacity <= 2048 && plan.lanes[0].tokens <= 2048,
        "dropped checkpoint cut under age_price > 0 must not expand 2048 chunk to {} ({} ms)",
        plan.token_capacity,
        plan.estimated_duration_ns() / MS
    );
    assert!(plan.estimated_duration_ns() < 500 * MS);
}

#[test]
fn deferred_prefill_never_selects_non_terminal_catalog_capacity_when_needs_terminal_false() {
    use crate::execution::GraphDescriptor;

    let caps = [128usize, 256, 512, 1024, 2048, 4096];
    let term_caps = [256usize, 512, 1024, 2048, 4096];
    let mut s = RequestScheduler::new(
        [4; 32],
        SchedulerLimits {
            max_active: 4,
            request_slots: 4,
            max_sequence_tokens: 16_384,
            prefill_chunk_size: 4096,
            pages: 2048,
            snapshots: 64,
        },
        SchedulerCapabilities {
            completion_token_capacity: 1,
            vocabulary: 1024,
            page_tokens: 128,
            vision: crate::model::VisionCapabilities::disabled(),
            extra_features_per_image: 0,
            draft_pages_per_request: 0,
            completion_inputs: vec![],
            async_grammar_graphs: vec![],
            speculative_allocations: vec![],
            state_rows_per_request: None,
            core_parameters: vec![],
        },
    )
    .unwrap();
    s.prefill_graphs(&caps).unwrap();
    s.terminal_prefill_graphs(&term_caps).unwrap();
    let make = |name: String, kind: GraphKind, batch: usize, cap: usize, handle: usize| {
        GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
            name,
            kind,
            sampling_mode: SamplingMode::General,
            confidence_width: 0,
            draft_tokens: 0,
            handle,
            batch_capacity: batch,
            token_capacity: cap,
            packed_token_capacity: 0,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
        }
    };
    let mut graphs = vec![
        make("init-1".into(), GraphKind::Init, 1, 1, 1),
        make("decode-1".into(), GraphKind::Decode, 1, 1, 2),
        make("snap-1".into(), GraphKind::Snapshot, 1, 1, 3),
    ];
    for (i, &c) in caps.iter().enumerate() {
        graphs.push(make(format!("p-{c}"), GraphKind::Prefill, 1, c, 100 + i));
    }
    for (i, &c) in term_caps.iter().enumerate() {
        graphs.push(make(format!("t-{c}"), GraphKind::TerminalPrefill, 1, c, 200 + i));
    }
    s.measured_graph_durations(&graphs).unwrap();
    set_cost(&mut s, GraphKind::Init, 1, 1, MS);
    set_cost(&mut s, GraphKind::Decode, 1, 1, 500 * MS);
    set_cost(&mut s, GraphKind::Snapshot, 1, 1, 2 * MS);
    // Price Prefill(128) far cheaper than 256..=4096 so it would dominate ValueRate if allowed
    // while deferred_prefill == true and needs_terminal == false (remaining = 4096).
    set_cost(&mut s, GraphKind::Prefill, 1, 128, MS);
    for &c in &term_caps {
        set_cost(&mut s, GraphKind::Prefill, 1, c, 500 * MS);
        set_cost(&mut s, GraphKind::TerminalPrefill, 1, c, 500 * MS);
    }

    let decoder = add(&mut s, 1, 256, 128);
    ready(&mut s, &[decoder]);
    let prompt = add(&mut s, 2, 4352, 64);
    initialize(&mut s, prompt);
    // Simulate prior non-terminal chunk leaving remaining = 4096 > window (128) with deferred_prefill.
    {
        let r = s.request_mut(prompt).unwrap();
        r.consumed_tokens = 256;
        r.scheduled_consumed = 256;
        r.deferred_prefill = true;
    }
    let plan = s.phase_plan(GraphKind::Prefill, Some(prompt));
    assert_ne!(
        plan.token_capacity, 128,
        "non-terminal-catalog capacity 128 must never be selected while deferred_prefill is set"
    );
    assert!(plan.token_capacity >= 256);
    // Also verify ordinary s.plan() (with decoder age_price > 0) never picks Prefill(128).
    let (values, age_price, _) = s.lane_values(s.window_remaining().unwrap());
    assert!(age_price > 0.0);
    let mut candidates = Vec::new();
    s.candidates(&mut candidates, &values, age_price);
    assert!(
        !candidates.iter().any(|c| c.kind == GraphKind::Prefill && c.capacity == 128),
        "Prefill(128) candidate must be excluded while deferred_prefill is set"
    );
}

#[test]
fn resize_prefill_uses_terminal_catalog_under_deferred_prefill_and_atomic_span() {
    use crate::execution::GraphDescriptor;

    let caps = [128usize, 256, 512, 1024, 2048, 4096, 8192, 16384];
    let term_caps = [256usize, 512, 1024, 2048, 4096, 8192, 16384];
    let mut s = RequestScheduler::new(
        [5; 32],
        SchedulerLimits {
            max_active: 4,
            request_slots: 4,
            max_sequence_tokens: 32_768,
            prefill_chunk_size: 16_384,
            pages: 4_096,
            snapshots: 2,
        },
        SchedulerCapabilities {
            completion_token_capacity: 1,
            vocabulary: 1024,
            page_tokens: 128,
            vision: crate::model::VisionCapabilities::disabled(),
            extra_features_per_image: 0,
            draft_pages_per_request: 0,
            completion_inputs: vec![],
            async_grammar_graphs: vec![],
            speculative_allocations: vec![],
            state_rows_per_request: None,
            core_parameters: vec![],
        },
    )
    .unwrap();
    s.prefill_graphs(&caps).unwrap();
    s.terminal_prefill_graphs(&term_caps).unwrap();
    let make = |name: String, kind: GraphKind, batch: usize, cap: usize, handle: usize| {
        GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
            name,
            kind,
            sampling_mode: SamplingMode::General,
            confidence_width: 0,
            draft_tokens: 0,
            handle,
            batch_capacity: batch,
            token_capacity: cap,
            packed_token_capacity: 0,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
        }
    };
    let mut graphs = vec![
        make("init-1".into(), GraphKind::Init, 1, 1, 1),
        make("decode-1".into(), GraphKind::Decode, 1, 1, 2),
        make("snap-1".into(), GraphKind::Snapshot, 1, 1, 3),
    ];
    for (i, &c) in caps.iter().enumerate() {
        graphs.push(make(format!("p-{c}"), GraphKind::Prefill, 1, c, 100 + i));
    }
    for (i, &c) in term_caps.iter().enumerate() {
        graphs.push(make(format!("t-{c}"), GraphKind::TerminalPrefill, 1, c, 200 + i));
    }
    s.measured_graph_durations(&graphs).unwrap();
    set_cost(&mut s, GraphKind::Init, 1, 1, MS);
    set_cost(&mut s, GraphKind::Decode, 1, 1, 28 * MS);
    set_cost(&mut s, GraphKind::Snapshot, 1, 1, 2 * MS);
    for &c in &caps {
        set_cost(&mut s, GraphKind::Prefill, 1, c, (c as u64 / 4).max(40) * MS);
    }
    for &c in &term_caps {
        set_cost(&mut s, GraphKind::TerminalPrefill, 1, c, ((c as u64 / 4).max(40) + 12) * MS);
    }

    let decoder = add(&mut s, 1, 256, 128);
    ready(&mut s, &[decoder]);
    let heavy = add(&mut s, 2, 20_000, 64);
    // Span [2176..18500] (len 16324 <= prefill_chunk_size 16384) clamps work from start=2048
    // to 128 tokens for both capacity=256 and max_capacity=16384 (2048 + 16384 = 18432 < 18500).
    s.set_prefill_spans(heavy, &[2176..18_500]).unwrap();
    s.request_mut(heavy).unwrap().message_boundaries = vec![2176, 20_000];
    initialize(&mut s, heavy);
    {
        let r = s.request_mut(heavy).unwrap();
        r.consumed_tokens = 2048;
        r.scheduled_consumed = 2048;
        r.deferred_prefill = true;
    }
    // Exhaust free snapshots so checkpoint_cut returns None, leaving 128 tokens before atomic span
    // [2176..19000]. resize_prefill must pick capacity 256 from terminal_prefill_catalog (Prefill)
    // instead of 128 (unregistered in TerminalPrefill) and falling through to stale TerminalPrefill.
    s.free_snapshots.clear();
    let (values, age_price, scale) = s.lane_values(s.window_remaining().unwrap());
    assert!(age_price > 0.0);
    let slot = heavy.slot as usize;
    let candidate = Candidate {
        host_lengths: None,
        draft_tokens: 0,
        packed_token_capacity: 0,
        kind: GraphKind::TerminalPrefill,
        mask: 1u64 << slot,
        batch: 1,
        capacity: 256,
        prefill_capacity: 0,
        prefill_slot: None,
        work: 128,
        duration_ns: 76 * MS,
        rate: ValueRate::new(76 * MS, 1.0, age_price),
        feedback: true,
        cold_seed_prefill: false,
    };
    let plan = s
        .available_plan(candidate, &values, age_price, scale, PlanOrigin::Ordinary)
        .unwrap();
    assert_eq!(
        (plan.kind, plan.token_capacity, plan.lanes[0].tokens),
        (GraphKind::Prefill, 256, 128),
        "resize_prefill under deferred_prefill + atomic span must resize to Prefill(256, work=128)"
    );
    // Also verify zero-age solo path resizes cleanly to Prefill(256, work=128).
    let solo_plan = s
        .available_plan(candidate, &values, 0.0, scale, PlanOrigin::Ordinary)
        .unwrap();
    assert_eq!(
        (solo_plan.kind, solo_plan.token_capacity, solo_plan.lanes[0].tokens),
        (GraphKind::Prefill, 256, 128)
    );
}

#[test]
fn service_rates_falls_back_to_measured_prefill_when_terminal_unmeasured_under_active_decoders() {
    use crate::execution::GraphDescriptor;

    let caps = [128usize, 256, 512, 1024, 2048, 4096, 8192, 16384];
    let term_caps = [256usize, 512, 1024, 2048, 4096, 8192, 16384];
    let make_sched = |terminal_catalog: &[usize]| -> RequestScheduler {
        let mut s = RequestScheduler::new(
            [6; 32],
            SchedulerLimits {
                max_active: 4,
                request_slots: 4,
                max_sequence_tokens: 32_768,
                prefill_chunk_size: 16_384,
                pages: 4_096,
                snapshots: 64,
            },
            SchedulerCapabilities {
                completion_token_capacity: 1,
                vocabulary: 1024,
                page_tokens: 128,
                vision: crate::model::VisionCapabilities::disabled(),
                extra_features_per_image: 0,
                draft_pages_per_request: 0,
                completion_inputs: vec![],
                async_grammar_graphs: vec![],
                speculative_allocations: vec![],
                state_rows_per_request: None,
                core_parameters: vec![],
            },
        )
        .unwrap();
        s.prefill_graphs(&caps).unwrap();
        s.terminal_prefill_graphs(terminal_catalog).unwrap();
        let make = |name: String, kind: GraphKind, batch: usize, cap: usize, handle: usize| {
            GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
                name,
                kind,
                sampling_mode: SamplingMode::General,
                confidence_width: 0,
                draft_tokens: 0,
                handle,
                batch_capacity: batch,
                token_capacity: cap,
                packed_token_capacity: 0,
                prefill_capacity: 0,
                estimated_duration_ns: 0,
                input_bindings: vec![],
                tuned_bindings: vec![],
            }
        };
        let mut graphs = vec![
            make("init-1".into(), GraphKind::Init, 1, 1, 1),
            make("decode-1".into(), GraphKind::Decode, 1, 1, 2),
            make("snap-1".into(), GraphKind::Snapshot, 1, 1, 3),
        ];
        for (i, &c) in caps.iter().enumerate() {
            graphs.push(make(format!("p-{c}"), GraphKind::Prefill, 1, c, 100 + i));
        }
        for (i, &c) in terminal_catalog.iter().enumerate() {
            graphs.push(make(format!("t-{c}"), GraphKind::TerminalPrefill, 1, c, 200 + i));
        }
        s.measured_graph_durations(&graphs).unwrap();
        set_cost(&mut s, GraphKind::Init, 1, 1, MS);
        set_cost(&mut s, GraphKind::Decode, 1, 1, 18 * MS);
        set_cost(&mut s, GraphKind::Snapshot, 1, 1, 2 * MS);
        // Measure Prefill(128) and Prefill(2048); leave all TerminalPrefill shapes unmeasured.
        set_cost(&mut s, GraphKind::Prefill, 1, 128, 40 * MS);
        set_cost(&mut s, GraphKind::Prefill, 1, 2048, 200 * MS);
        s
    };

    // Without active decoders, remaining 4096 <= max_terminal requires TerminalPrefill -> None.
    let mut solo = make_sched(&term_caps);
    let solo_prompt = add(&mut solo, 1, 4096, 64);
    initialize(&mut solo, solo_prompt);
    assert_eq!(solo.service_rates(solo.request(solo_prompt).unwrap()).0, None);

    // With an active age-priced decoder, service_rates falls back to measured Prefill(2048).
    let mut s = make_sched(&term_caps);
    let decoder = add(&mut s, 1, 256, 128);
    ready(&mut s, &[decoder]);
    let prompt = add(&mut s, 2, 4096, 64);
    initialize(&mut s, prompt);
    let rate = s
        .service_rates(s.request(prompt).unwrap())
        .0
        .expect("measured Prefill(2048) must provide fallback token_rate when TerminalPrefill is unmeasured");
    assert!((rate - (2048.0 / 200.0)).abs() < 1e-6, "unexpected fallback rate {rate}");

    // With !deferred_prefill and 128 absent from term_caps, Prefill(128) remains legal for a
    // 256-token prompt, so prefill_must_complete_terminally_from is false and fallback uses 128.
    let short_prompt = add(&mut s, 3, 256, 64);
    initialize(&mut s, short_prompt);
    assert!(!s.prefill_must_complete_terminally_from(s.request(short_prompt).unwrap(), 0, None));
    let short_rate = s
        .service_rates(s.request(short_prompt).unwrap())
        .0
        .expect("measured Prefill(128) absent from term_caps must supply fallback rate when !deferred_prefill");
    assert!((short_rate - (128.0 / 40.0)).abs() < 1e-6, "unexpected short rate {short_rate}");

    // With deferred_prefill = true, Prefill(128) is excluded and prefill_must_complete_terminally_from
    // returns true, suppressing the fallback even though Prefill(128) and Prefill(2048) are measured.
    s.request_mut(short_prompt).unwrap().deferred_prefill = true;
    assert!(s.prefill_must_complete_terminally_from(s.request(short_prompt).unwrap(), 0, None));
    assert_eq!(s.service_rates(s.request(short_prompt).unwrap()).0, None);

    // When term_caps covers every prefill capacity starting at 128 (window = 0), a 128-token
    // prompt has no legal non-terminal Prefill chunk, so prefill_must_complete_terminally_from
    // is true -> None.
    let mut s_full_term = make_sched(&caps);
    let dec2 = add(&mut s_full_term, 1, 256, 128);
    ready(&mut s_full_term, &[dec2]);
    let term_only_prompt = add(&mut s_full_term, 2, 128, 64);
    initialize(&mut s_full_term, term_only_prompt);
    assert!(s_full_term.prefill_must_complete_terminally_from(
        s_full_term.request(term_only_prompt).unwrap(),
        0,
        None
    ));
    assert_eq!(s_full_term.service_rates(s_full_term.request(term_only_prompt).unwrap()).0, None);
}

#[test]
fn service_rates_prefers_faster_feasible_prefill_over_slower_measured_terminal_under_active_decoders() {
    use crate::execution::GraphDescriptor;

    let caps = [128usize, 256, 512, 1024, 2048, 4096, 8192, 16384];
    let term_caps = [256usize, 512, 1024, 2048, 4096, 8192, 16384];
    let make_sched = || -> RequestScheduler {
        let mut s = RequestScheduler::new(
            [6; 32],
            SchedulerLimits {
                max_active: 4,
                request_slots: 4,
                max_sequence_tokens: 32_768,
                prefill_chunk_size: 16_384,
                pages: 4_096,
                snapshots: 64,
            },
            SchedulerCapabilities {
                completion_token_capacity: 1,
                vocabulary: 1024,
                page_tokens: 128,
                vision: crate::model::VisionCapabilities::disabled(),
                extra_features_per_image: 0,
                draft_pages_per_request: 0,
                completion_inputs: vec![],
                async_grammar_graphs: vec![],
                speculative_allocations: vec![],
                state_rows_per_request: None,
                core_parameters: vec![],
            },
        )
        .unwrap();
        s.prefill_graphs(&caps).unwrap();
        s.terminal_prefill_graphs(&term_caps).unwrap();
        let make = |name: String, kind: GraphKind, batch: usize, cap: usize, handle: usize| {
            GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
                name,
                kind,
                sampling_mode: SamplingMode::General,
                confidence_width: 0,
                draft_tokens: 0,
                handle,
                batch_capacity: batch,
                token_capacity: cap,
                packed_token_capacity: 0,
                prefill_capacity: 0,
                estimated_duration_ns: 0,
                input_bindings: vec![],
                tuned_bindings: vec![],
            }
        };
        let mut graphs = vec![
            make("init-1".into(), GraphKind::Init, 1, 1, 1),
            make("decode-1".into(), GraphKind::Decode, 1, 1, 2),
            make("snap-1".into(), GraphKind::Snapshot, 1, 1, 3),
        ];
        for (i, &c) in caps.iter().enumerate() {
            graphs.push(make(format!("p-{c}"), GraphKind::Prefill, 1, c, 100 + i));
        }
        for (i, &c) in term_caps.iter().enumerate() {
            graphs.push(make(format!("t-{c}"), GraphKind::TerminalPrefill, 1, c, 200 + i));
        }
        s.measured_graph_durations(&graphs).unwrap();
        set_cost(&mut s, GraphKind::Init, 1, 1, MS);
        set_cost(&mut s, GraphKind::Decode, 1, 1, 18 * MS);
        set_cost(&mut s, GraphKind::Snapshot, 1, 1, 2 * MS);
        // Measure a slower padded TerminalPrefill(16384) alongside faster non-terminal Prefill shapes.
        set_cost(&mut s, GraphKind::TerminalPrefill, 1, 16384, 1_000 * MS);
        set_cost(&mut s, GraphKind::Prefill, 1, 4096, 200 * MS);
        set_cost(&mut s, GraphKind::Prefill, 1, 128, 20 * MS);
        s
    };

    // Active age-priced decoder (!deferred_prefill): 8192-token prompt can legally chunk via
    // Prefill(4096) (20.48 tok/ms), which must beat slower measured TerminalPrefill(16384) (8.193 tok/ms).
    let mut s = make_sched();
    let decoder = add(&mut s, 1, 256, 128);
    ready(&mut s, &[decoder]);
    let prompt = add(&mut s, 2, 8192, 64);
    initialize(&mut s, prompt);
    let rate = s
        .service_rates(s.request(prompt).unwrap())
        .0
        .expect("service_rates must return the faster feasible Prefill(4096) rate");
    assert!(
        (rate - (4096.0 / 200.0)).abs() < 1e-6,
        "expected faster feasible Prefill(4096) rate 20.48, got {rate}"
    );

    // For a 256-token prompt with 128 absent from term_caps: !deferred_prefill allows Prefill(128)
    // (6.4 tok/ms > 0.257 tok/ms), while deferred_prefill = true excludes Prefill(128) and uses
    // only measured TerminalPrefill(16384) (257 / 1000 = 0.257 tok/ms).
    let short_prompt = add(&mut s, 3, 256, 64);
    initialize(&mut s, short_prompt);
    let short_rate = s.service_rates(s.request(short_prompt).unwrap()).0.unwrap();
    assert!(
        (short_rate - (128.0 / 20.0)).abs() < 1e-6,
        "expected feasible Prefill(128) rate 6.4, got {short_rate}"
    );
    s.request_mut(short_prompt).unwrap().deferred_prefill = true;
    let deferred_rate = s.service_rates(s.request(short_prompt).unwrap()).0.unwrap();
    assert!(
        (deferred_rate - (257.0 / 1000.0)).abs() < 1e-6,
        "deferred_prefill must exclude Prefill(128) and use TerminalPrefill(16384) rate 0.257, got {deferred_rate}"
    );

    // Solo prompt (no active age-priced streams) uses prefill_requires_terminal_completion_from
    // and therefore skips non-terminal Prefill(4096), returning TerminalPrefill(16384) (8.193 tok/ms).
    let mut solo = make_sched();
    let solo_prompt = add(&mut solo, 1, 8192, 64);
    initialize(&mut solo, solo_prompt);
    let solo_rate = solo.service_rates(solo.request(solo_prompt).unwrap()).0.unwrap();
    assert!(
        (solo_rate - (8193.0 / 1000.0)).abs() < 1e-6,
        "solo prompt must use TerminalPrefill(16384) rate 8.193, got {solo_rate}"
    );

    // Active Decode under PolicyConfig::throughput() (decode_age_price == 0.0) has no active
    // age-priced stream and also uses prefill_requires_terminal_completion_from (8.193 tok/ms).
    let mut tp = make_sched();
    tp.configure_policy(PolicyConfig::throughput()).unwrap();
    let tp_dec = add(&mut tp, 1, 256, 128);
    ready(&mut tp, &[tp_dec]);
    let tp_prompt = add(&mut tp, 2, 8192, 64);
    initialize(&mut tp, tp_prompt);
    assert!(!tp.has_active_age_priced_stream());
    let tp_rate = tp.service_rates(tp.request(tp_prompt).unwrap()).0.unwrap();
    assert!(
        (tp_rate - (8193.0 / 1000.0)).abs() < 1e-6,
        "zero-age decoder must use TerminalPrefill(16384) rate 8.193, got {tp_rate}"
    );
}

#[test]
fn has_active_age_priced_stream_covers_resume_and_terminal_cleanup_branches() {
    // 1. RequestPhase::Resume with decode_age_price > 0 drains nonterminal Prefill;
    //    under throughput (decode_age_price == 0), nonterminal Prefill pipelines.
    let mut s_bal = interactive_engine(2, false);
    let resuming = add(&mut s_bal, 1, 64, 128);
    initialize(&mut s_bal, resuming);
    {
        let r = s_bal.request_mut(resuming).unwrap();
        r.phase = RequestPhase::Resume;
        r.consumed_tokens = 64;
        r.scheduled_consumed = 64;
        r.generated_tokens = 0;
    }
    let prefill = add(&mut s_bal, 2, 32768, 128);
    initialize(&mut s_bal, prefill);
    assert!(s_bal.has_active_age_priced_stream());
    let plan = s_bal.phase_plan(GraphKind::Prefill, Some(prefill));
    assert!(s_bal.plan_requires_feedback(&plan));
    assert!(s_bal.plan_requires_empty_queue(&plan));

    // Solo prefill and active Decode under throughput (decode_age_price == 0) keep two-frame
    // pipelining without a terminal_cleanup stream.
    let mut s_tp_solo = interactive_engine(2, false);
    s_tp_solo.configure_policy(PolicyConfig::throughput()).unwrap();
    let solo_tp = add(&mut s_tp_solo, 1, 32768, 128);
    initialize(&mut s_tp_solo, solo_tp);
    assert!(!s_tp_solo.has_active_age_priced_stream());
    let plan_solo_tp = s_tp_solo.phase_plan(GraphKind::Prefill, Some(solo_tp));
    assert!(!s_tp_solo.plan_requires_feedback(&plan_solo_tp));

    let mut s_tp_dec = interactive_engine(2, false);
    s_tp_dec.configure_policy(PolicyConfig::throughput()).unwrap();
    let decoding_tp = add(&mut s_tp_dec, 1, 64, 128);
    ready(&mut s_tp_dec, &[decoding_tp]);
    let prefill_dec_tp = add(&mut s_tp_dec, 2, 32768, 128);
    initialize(&mut s_tp_dec, prefill_dec_tp);
    assert!(!s_tp_dec.has_active_age_priced_stream());
    let plan_dec_tp = s_tp_dec.phase_plan(GraphKind::Prefill, Some(prefill_dec_tp));
    assert!(!s_tp_dec.plan_requires_feedback(&plan_dec_tp));

    let mut s_tp = interactive_engine(2, false);
    s_tp.configure_policy(PolicyConfig::throughput()).unwrap();
    let resuming_tp = add(&mut s_tp, 1, 64, 128);
    initialize(&mut s_tp, resuming_tp);
    {
        let r = s_tp.request_mut(resuming_tp).unwrap();
        r.phase = RequestPhase::Resume;
        r.consumed_tokens = 64;
        r.scheduled_consumed = 64;
        r.generated_tokens = 0;
    }
    let prefill_tp = add(&mut s_tp, 2, 32768, 128);
    initialize(&mut s_tp, prefill_tp);
    assert!(!s_tp.has_active_age_priced_stream());
    let plan_tp = s_tp.phase_plan(GraphKind::Prefill, Some(prefill_tp));
    assert!(!s_tp.plan_requires_feedback(&plan_tp));

    // 2. policy::terminal_cleanup(r) with terminal_age_price > 0 drains nonterminal Prefill even
    //    when decode_age_price == 0; zeroing terminal_age_price restores pipelining.
    let mut t = interactive_engine(2, false);
    t.configure_policy(PolicyConfig::throughput()).unwrap();
    assert_eq!(t.policy.decode_age_price, 0.0);
    assert!(t.policy.terminal_age_price > 0.0);
    let cleaning = add(&mut t, 1, 64, 1);
    initialize(&mut t, cleaning);
    let t_now = t.now_ns;
    {
        let r = t.request_mut(cleaning).unwrap();
        r.phase = RequestPhase::Snapshot;
        r.boundary_capture = None;
        r.accounting.terminal_since_ns = Some(t_now);
    }
    assert!(super::policy::terminal_cleanup(t.request(cleaning).unwrap()));
    let prefill_t = add(&mut t, 2, 32768, 128);
    initialize(&mut t, prefill_t);
    assert!(t.has_active_age_priced_stream());
    let plan_t = t.phase_plan(GraphKind::Prefill, Some(prefill_t));
    assert!(t.plan_requires_feedback(&plan_t));
    assert!(t.plan_requires_empty_queue(&plan_t));

    let mut t_zero = interactive_engine(2, false);
    t_zero
        .configure_policy(PolicyConfig { terminal_age_price: 0.0, ..PolicyConfig::throughput() })
        .unwrap();
    let cleaning_z = add(&mut t_zero, 1, 64, 1);
    initialize(&mut t_zero, cleaning_z);
    let tz_now = t_zero.now_ns;
    {
        let r = t_zero.request_mut(cleaning_z).unwrap();
        r.phase = RequestPhase::Snapshot;
        r.boundary_capture = None;
        r.accounting.terminal_since_ns = Some(tz_now);
    }
    let prefill_z = add(&mut t_zero, 2, 32768, 128);
    initialize(&mut t_zero, prefill_z);
    assert!(!t_zero.has_active_age_priced_stream());
    let plan_z = t_zero.phase_plan(GraphKind::Prefill, Some(prefill_z));
    assert!(!t_zero.plan_requires_feedback(&plan_z));
}

#[test]
fn add_candidate_excludes_oversized_unmeasured_terminal_prefill_above_prefill_nat_fit() {
    use crate::execution::GraphDescriptor;

    let caps = [128usize, 256, 512, 1024];
    let term_caps = [256usize, 512, 1024];
    let mut s = RequestScheduler::new(
        [7; 32],
        SchedulerLimits {
            max_active: 4,
            request_slots: 4,
            max_sequence_tokens: 8_192,
            prefill_chunk_size: 1_024,
            pages: 1_024,
            snapshots: 64,
        },
        SchedulerCapabilities {
            completion_token_capacity: 1,
            vocabulary: 1024,
            page_tokens: 128,
            vision: crate::model::VisionCapabilities::disabled(),
            extra_features_per_image: 0,
            draft_pages_per_request: 0,
            completion_inputs: vec![],
            async_grammar_graphs: vec![],
            speculative_allocations: vec![],
            state_rows_per_request: None,
            core_parameters: vec![],
        },
    )
    .unwrap();
    s.prefill_graphs(&caps).unwrap();
    s.terminal_prefill_graphs(&term_caps).unwrap();
    let make = |name: String, kind: GraphKind, batch: usize, cap: usize, handle: usize| {
        GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
            name,
            kind,
            sampling_mode: SamplingMode::General,
            confidence_width: 0,
            draft_tokens: 0,
            handle,
            batch_capacity: batch,
            token_capacity: cap,
            packed_token_capacity: 0,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
        }
    };
    let mut graphs = vec![
        make("init-1".into(), GraphKind::Init, 1, 1, 1),
        make("decode-1".into(), GraphKind::Decode, 1, 1, 2),
        make("snap-1".into(), GraphKind::Snapshot, 1, 1, 3),
    ];
    for (i, &c) in caps.iter().enumerate() {
        graphs.push(make(format!("p-{c}"), GraphKind::Prefill, 1, c, 100 + i));
    }
    for (i, &c) in term_caps.iter().enumerate() {
        graphs.push(make(format!("t-{c}"), GraphKind::TerminalPrefill, 1, c, 200 + i));
    }
    s.measured_graph_durations(&graphs).unwrap();
    set_cost(&mut s, GraphKind::Init, 1, 1, MS);
    set_cost(&mut s, GraphKind::Decode, 1, 1, 500 * MS);
    set_cost(&mut s, GraphKind::Snapshot, 1, 1, 2 * MS);
    // Measure Prefill(128) at 50 ms and sibling Prefill(256) at 1 ms, leaving all TerminalPrefill
    // shapes unmeasured. For a 128-token prompt, nat_fit is 128 (GraphKind::Prefill) while
    // oversized capacity 256 resolves to GraphKind::TerminalPrefill (which prune_padding cannot
    // prune against Prefill(128) because kinds differ).
    set_cost(&mut s, GraphKind::Prefill, 1, 128, 50 * MS);
    set_cost(&mut s, GraphKind::Prefill, 1, 256, MS);

    let decoder = add(&mut s, 1, 256, 128);
    ready(&mut s, &[decoder]);
    let prompt = add(&mut s, 2, 128, 64);
    initialize(&mut s, prompt);

    let (values, age_price, _) = s.lane_values(s.window_remaining().unwrap());
    assert!(age_price > 0.0);
    let mut candidates = Vec::new();
    s.candidates(&mut candidates, &values, age_price);
    assert!(
        !candidates.iter().any(|c| c.kind == GraphKind::TerminalPrefill && c.capacity > 128),
        "oversized unmeasured TerminalPrefill > nat_fit=128 must be excluded in add_candidate"
    );
    let plan = s.plan().unwrap();
    assert_eq!(
        (plan.kind, plan.token_capacity, plan.lanes[0].tokens),
        (GraphKind::Prefill, 128, 128)
    );
}

#[test]
fn interpolated_unmeasured_prefill_returns_discovery_even_when_refresh_or_acceptance_ready() {
    let mut s = RequestScheduler::new(
        [7; 32],
        SchedulerLimits {
            max_active: 2,
            request_slots: 2,
            max_sequence_tokens: 8_192,
            prefill_chunk_size: 4_096,
            pages: 1_024,
            snapshots: 256,
        },
        SchedulerCapabilities {
            completion_token_capacity: 16,
            vocabulary: 1024,
            page_tokens: 64,
            vision: crate::model::VisionCapabilities::disabled(),
            extra_features_per_image: 0,
            draft_pages_per_request: 0,
            completion_inputs: vec![],
            async_grammar_graphs: vec![],
            speculative_allocations: vec![],
            state_rows_per_request: None,
            core_parameters: vec![],
        },
    )
    .unwrap();
    s.enable_speculation(&[1, 8]).unwrap();
    let mut graphs = super::tests::duration_graphs(2);
    graphs.retain(|g| {
        if g.kind == GraphKind::Prefill {
            matches!(g.token_capacity, 64 | 512 | 4_096)
        } else if g.kind == GraphKind::Speculative {
            matches!(g.token_capacity, 1 | 8)
        } else {
            true
        }
    });
    for g in &mut graphs {
        g.estimated_duration_ns = if g.kind == GraphKind::Prefill && g.token_capacity == 512 {
            0
        } else {
            20 * MS
        };
    }
    s.prefill_graphs(&[64, 512, 4_096]).unwrap();
    s.measured_graph_durations(&graphs).unwrap();

    // Measure Prefill(64) before TTL advance so it is a feasible stale refresh target.
    set_cost(&mut s, GraphKind::Prefill, 1, 64, 20 * MS);
    s.advance_to(s.now_ns + s.policy.estimate_ttl_ns).unwrap();
    set_cost(&mut s, GraphKind::Init, 1, 1, MS);
    set_cost(&mut s, GraphKind::Decode, 2, 1, 200 * MS);
    set_cost(&mut s, GraphKind::Decode, 1, 1, 200 * MS);
    set_cost(&mut s, GraphKind::Speculative, 1, 1, 200 * MS);
    set_cost(&mut s, GraphKind::Speculative, 1, 8, 50 * MS);
    set_cost(&mut s, GraphKind::Speculative, 2, 1, 200 * MS);
    set_cost(&mut s, GraphKind::Speculative, 2, 8, 200 * MS);
    set_cost(&mut s, GraphKind::Prefill, 1, 4_096, 1_000 * MS);
    assert!(!s.costs.is_fresh(cost::Key { drafts: 0, kind: GraphKind::Prefill, batch: 1, tokens: 64, prefill: 0, packed: 0 }));
    assert!(s
        .costs
        .observation(cost::Key { drafts: 0, kind: GraphKind::Prefill, batch: 1, tokens: 512, prefill: 0, packed: 0 })
        .and_then(|(_, observed, _)| observed)
        .is_none());

    let decoder = add(&mut s, 1, 64, 128);
    ready(&mut s, &[decoder]);
    let prompt = add(&mut s, 2, 4_096, 64);
    initialize(&mut s, prompt);


    let (values, age_price, _) = s.lane_values(s.window_remaining().unwrap());
    assert!(age_price > 0.0);

    // Precondition: interpolated Prefill(512) has positive duration, wins ordinary selection,
    // and acceptance_probe would fire if select_plan() failed to detect ordinary_unmeasured.
    let mut candidates = Vec::new();
    s.candidates(&mut candidates, &values, age_price);
    let ordinary_count = s.prune_padding(&mut candidates);
    let interp_512 = candidates[..ordinary_count]
        .iter()
        .copied()
        .find(|c| c.kind == GraphKind::Prefill && c.capacity == 512)
        .expect("interpolated Prefill(512) candidate must be generated");
    assert!(interp_512.rate.duration_ns > 0);
    assert!(
        s.acceptance_probe(interp_512, &values, age_price).is_some(),
        "precondition: acceptance_probe must return Some so this test catches AcceptanceStart leaks"
    );

    // Case 1: refresh_ready() == true with feasible stale Prefill(64) must NOT displace Discovery.
    s.refresh.credit_ns = refresh::CREDIT_CAP_NS;
    s.refresh.acceptance_credit_ns = 0.0;
    assert!(s.refresh_ready());
    let plan_refresh = s.plan().unwrap();
    assert_eq!(
        (plan_refresh.kind, plan_refresh.token_capacity, plan_refresh.origin),
        (GraphKind::Prefill, 512, PlanOrigin::Discovery),
        "unmeasured interpolated Prefill(512) must return PlanOrigin::Discovery, not RefreshStart or Ordinary"
    );

    // Case 2: acceptance_ready() == true with active acceptance_probe must NOT leak AcceptanceStart.
    s.refresh.credit_ns = 0.0;
    s.refresh.acceptance_credit_ns = refresh::CREDIT_CAP_NS;
    assert!(s.refresh.acceptance_ready());
    let plan_accept = s.plan().unwrap();
    assert_eq!(
        (plan_accept.kind, plan_accept.token_capacity, plan_accept.origin),
        (GraphKind::Prefill, 512, PlanOrigin::Discovery),
        "unmeasured interpolated Prefill(512) must return PlanOrigin::Discovery, not AcceptanceStart or Ordinary"
    );

    // Case 3: #[cfg(test)] phase_plan must also classify interpolated unmeasured prefill as Discovery.
    let phase = s.phase_plan(GraphKind::Prefill, Some(prompt));
    assert_eq!(
        (phase.kind, phase.token_capacity, phase.origin),
        (GraphKind::Prefill, 512, PlanOrigin::Discovery),
        "phase_plan must also mark interpolated unmeasured Prefill as PlanOrigin::Discovery"
    );
}

#[test]
fn first_output_wait_preserved_across_age_priced_non_terminal_prefill_chunks() {
    let make_scheduler = |policy: PolicyConfig| {
        let mut s = prefill_catalog_engine(
            SchedulerLimits {
                max_active: 8,
                request_slots: 8,
                max_sequence_tokens: 8192,
                prefill_chunk_size: 2048,
                pages: 4096,
                snapshots: 256,
            },
            &[128, 256, 512, 1024, 2048],
            &[256, 512, 1024, 2048],
            true,
            |cap| match cap {
                128 => 12 * MS,
                256 => 5 * MS,
                512 => 10 * MS,
                1024 => 80 * MS,
                2048 => 160 * MS,
                _ => 200 * MS,
            },
            |cap| match cap {
                256 => 20 * MS,
                512 => 40 * MS,
                1024 => 90 * MS,
                2048 => 180 * MS,
                _ => 220 * MS,
            },
        );
        s.configure_policy(policy).unwrap();
        set_cost(&mut s, GraphKind::Decode, 1, 1, 2 * MS);
        set_cost(&mut s, GraphKind::Snapshot, 1, 1, 1 * MS);
        s
    };

    // 1. Prompt fitting in TERMINAL_PREFILL (1024 <= 2048) under active age-priced decoder
    //    preserves first_output_wait_ns across chunk 0 (!deferred_prefill -> sets deferred_prefill)
    //    and chunk 1 (deferred_prefill == true, remaining suffix still fits in TERMINAL_PREFILL).
    let mut s = make_scheduler(PolicyConfig {
        checkpoint_extra_work_fraction: 0.5,
        ..Default::default()
    });
    assert!(s.policy.decode_age_price > 0.0);
    let dec = add(&mut s, 1, 64, 1024);
    ready(&mut s, &[dec]);
    assert!(s.has_active_age_priced_stream());

    let short = add(&mut s, 2, 1024, 64);
    let short_arrival = s.now_ns;
    initialize(&mut s, short);
    s.advance_to(short_arrival + 100 * MS).unwrap();

    // Chunk 0: non-terminal Prefill(512) (512 remaining > window 128).
    let c0 = s.phase_plan(GraphKind::Prefill, Some(short));
    assert_eq!(c0.kind, GraphKind::Prefill);
    assert!(c0.lanes[0].tokens > 0 && c0.lanes[0].tokens < 1024);
    assert!(!s.request(short).unwrap().deferred_prefill);
    let f0 = Fence(s.submitted.0 + 1);
    s.commit(&c0, f0).unwrap();
    assert!(s.request(short).unwrap().deferred_prefill);
    assert!(s.request(short).unwrap().checkpoint_capture.is_none());
    s.advance_to(s.now_ns + 10 * MS).unwrap();
    let rec0 = completion_records(&s, &c0, f0, 0);
    s.complete(f0, &rec0, gpu_time(10 * MS)).unwrap();
    let req0 = s.request(short).unwrap();
    assert_eq!(req0.accounting.first_output_wait_ns, short_arrival);
    assert!(req0.accounting.last_progress_ns > short_arrival);
    assert!(req0.deferred_prefill);
    let consumed_after_c0 = req0.consumed_tokens as usize;
    assert!(consumed_after_c0 > 0 && consumed_after_c0 < 1024);

    // Chunk 1: second non-terminal Prefill chunk while deferred_prefill == true.
    s.advance_to(s.now_ns + 50 * MS).unwrap();
    let c1 = s.phase_plan(GraphKind::Prefill, Some(short));
    assert_eq!(c1.kind, GraphKind::Prefill);
    assert!(consumed_after_c0 + c1.lanes[0].tokens < 1024);
    let f1 = Fence(s.submitted.0 + 1);
    s.commit(&c1, f1).unwrap();
    assert!(s.request(short).unwrap().deferred_prefill);
    assert!(s.request(short).unwrap().checkpoint_capture.is_none());
    s.advance_to(s.now_ns + 5 * MS).unwrap();
    let rec1 = completion_records(&s, &c1, f1, 0);
    s.complete(f1, &rec1, gpu_time(5 * MS)).unwrap();
    let req1 = s.request(short).unwrap();
    assert_eq!(req1.accounting.first_output_wait_ns, short_arrival);
    assert!(req1.deferred_prefill);

    // 2. Prompt exceeding max_terminal at admission (3072 > 2048) resets first_output_wait_ns
    //    on every non-terminal Prefill chunk, including once its remaining suffix drops <= 2048.
    let long = add(&mut s, 3, 3072, 64);
    let long_arrival = s.now_ns;
    initialize(&mut s, long);
    s.advance_to(long_arrival + 100 * MS).unwrap();
    for _ in 0..3 {
        let lp = s.phase_plan(GraphKind::Prefill, Some(long));
        assert_eq!(lp.kind, GraphKind::Prefill);
        let lf = Fence(s.submitted.0 + 1);
        s.commit(&lp, lf).unwrap();
        assert!(s.request(long).unwrap().checkpoint_capture.is_none());
        s.advance_to(s.now_ns + 10 * MS).unwrap();
        let lr = completion_records(&s, &lp, lf, 0);
        s.complete(lf, &lr, gpu_time(10 * MS)).unwrap();
        assert_eq!(
            s.request(long).unwrap().accounting.first_output_wait_ns,
            s.now_ns
        );
    }
    let long_rem = 3072 - s.request(long).unwrap().consumed_tokens as usize;
    assert!(long_rem <= 2048 && long_rem > 0, "expected remaining suffix <= max_terminal, got {long_rem}");

    // 3. RetentionRole::Message checkpoint split (checkpoint_capture.is_some(), role != Anchor)
    //    resets first_output_wait_ns even under an active age-priced decoder on a single-graph
    //    prompt. Uses a plain PREFILL engine where Prefill can arm boundary checkpoint captures.
    let mut plain = interactive_engine(4, false);
    plain.prefill_graphs(&[64, 128, 256, 512, 1024, 2048, 4096]).unwrap();
    plain.configure_policy(PolicyConfig {
        checkpoint_extra_work_fraction: 0.8,
        ..Default::default()
    }).unwrap();
    set_cost(&mut plain, GraphKind::Prefill, 1, 64, 5 * MS);
    set_cost(&mut plain, GraphKind::Prefill, 1, 128, 7 * MS);
    set_cost(&mut plain, GraphKind::Prefill, 1, 256, 12 * MS);
    set_cost(&mut plain, GraphKind::Prefill, 1, 512, 24 * MS);
    set_cost(&mut plain, GraphKind::Prefill, 1, 4096, 80 * MS);
    set_cost(&mut plain, GraphKind::Snapshot, 1, 1, 1 * MS);
    let plain_dec = add(&mut plain, 1, 64, 1024);
    ready(&mut plain, &[plain_dec]);
    assert!(plain.policy.decode_age_price > 0.0 && plain.has_active_age_priced_stream());
    let msg = plain
        .admit(RequestSpec {
            prompt: vec![55; 204],
            message_boundaries: vec![128, 202],
            conditioning: vec![],
            max_new_tokens: 64,
            grammar_constrained: false,
            prompt_logprobs: false,
            prefill_only: false,
            growable_output: false,
            preserve_message_anchor: false,
            cache_write_policy: Default::default(),
        })
        .unwrap();
    let msg_arrival = plain.now_ns;
    initialize(&mut plain, msg);
    plain.advance_to(msg_arrival + 100 * MS).unwrap();
    let msg_plan = plain.phase_plan(GraphKind::Prefill, Some(msg));
    assert_eq!(msg_plan.kind, GraphKind::Prefill);
    assert_eq!(msg_plan.lanes[0].tokens, 128);
    let msg_fence = Fence(plain.submitted.0 + 1);
    plain.commit(&msg_plan, msg_fence).unwrap();
    assert_eq!(
        plain.request(msg).unwrap().checkpoint_capture.map(|c| (c.role, c.endpoint)),
        Some((RetentionRole::Message, 128))
    );
    plain.advance_to(plain.now_ns + 7 * MS).unwrap();
    let msg_rec = completion_records(&plain, &msg_plan, msg_fence, 0);
    plain.complete(msg_fence, &msg_rec, gpu_time(7 * MS)).unwrap();
    assert_eq!(
        plain.request(msg).unwrap().accounting.first_output_wait_ns,
        plain.now_ns
    );

    // 4. PolicyConfig::throughput() (decode_age_price == 0.0) resets first_output_wait_ns
    //    on non-terminal Prefill chunks even when an active terminal-cleanup stream makes
    //    has_active_age_priced_stream() true.
    let mut tp = make_scheduler(PolicyConfig::throughput());
    assert_eq!(tp.policy.decode_age_price, 0.0);
    assert!(tp.policy.terminal_age_price > 0.0);
    let cleaning = add(&mut tp, 1, 64, 1);
    initialize(&mut tp, cleaning);
    let cleaning_now = tp.now_ns;
    {
        let r = tp.request_mut(cleaning).unwrap();
        r.phase = RequestPhase::Snapshot;
        r.boundary_capture = None;
        r.accounting.terminal_since_ns = Some(cleaning_now);
    }
    assert!(super::policy::terminal_cleanup(tp.request(cleaning).unwrap()));
    assert!(tp.has_active_age_priced_stream());

    let tp_prompt = add(&mut tp, 2, 1024, 64);
    let tp_arrival = tp.now_ns;
    initialize(&mut tp, tp_prompt);
    tp.advance_to(tp_arrival + 100 * MS).unwrap();
    let tp_plan = tp.phase_plan(GraphKind::Prefill, Some(tp_prompt));
    assert_eq!(tp_plan.kind, GraphKind::Prefill);
    assert!(tp_plan.lanes[0].tokens > 0 && tp_plan.lanes[0].tokens < 1024);
    let tp_fence = Fence(tp.submitted.0 + 1);
    tp.commit(&tp_plan, tp_fence).unwrap();
    assert!(tp.request(tp_prompt).unwrap().checkpoint_capture.is_none());
    tp.advance_to(tp.now_ns + 10 * MS).unwrap();
    let tp_rec = completion_records(&tp, &tp_plan, tp_fence, 0);
    tp.complete(tp_fence, &tp_rec, gpu_time(10 * MS)).unwrap();
    assert_eq!(
        tp.request(tp_prompt).unwrap().accounting.first_output_wait_ns,
        tp.now_ns
    );
}

#[test]
fn deferred_terminal_prefill_at_checkpoint_cut_credits_reconciled_segment_wait() {
    let mut s = prefill_catalog_engine(
        SchedulerLimits {
            max_active: 8,
            request_slots: 8,
            max_sequence_tokens: 8192,
            prefill_chunk_size: 2048,
            pages: 4096,
            snapshots: 256,
        },
        &[128, 256, 512, 1024, 2048],
        &[256, 512, 1024, 2048],
        true,
        |cap| match cap {
            128 => 5 * MS,
            256 => 8 * MS,
            512 => 10 * MS,
            1024 => 40 * MS,
            2048 => 120 * MS,
            _ => 200 * MS,
        },
        |cap| match cap {
            256 => 10 * MS,
            512 => 18 * MS,
            1024 => 45 * MS,
            2048 => 130 * MS,
            _ => 200 * MS,
        },
    );
    s.configure_policy(PolicyConfig {
        checkpoint_extra_work_fraction: 0.5,
        ..Default::default()
    })
    .unwrap();
    set_cost(&mut s, GraphKind::Snapshot, 1, 1, 1 * MS);
    set_cost(&mut s, GraphKind::Decode, 1, 1, 10 * MS);

    let decoder = add(&mut s, 1, 64, 1024);
    ready(&mut s, &[decoder]);

    // Case 1: Single-prefill-eligible prompt (1536 <= max_terminal=2048) with interior
    // RetentionRole::Anchor at 1534 (prompt_tokens - 2). After running non-terminal
    // Prefill(512) chunks (deferred_prefill = true), the completing TerminalPrefill(512)
    // landing on cut=1534 (tokens=510) credits first_output_value across the reconciled
    // segment (1534 - 0) / 1536 without inflating prefill_token * 510, beating both a
    // smaller non-terminal Prefill(256) chunk and the active decoder under waiting age.
    let single = s
        .admit(RequestSpec {
            prompt: vec![11; 1536],
            message_boundaries: vec![1534],
            conditioning: vec![],
            max_new_tokens: 64,
            grammar_constrained: false,
            prompt_logprobs: false,
            prefill_only: false,
            growable_output: false,
            preserve_message_anchor: false,
            cache_write_policy: Default::default(),
        })
        .unwrap();
    let arrival = s.now_ns;
    initialize(&mut s, single);
    s.advance_to(arrival + 50 * MS).unwrap();

    while 1534 - s.request(single).unwrap().consumed_tokens as usize > 512 {
        let px = s.phase_plan(GraphKind::Prefill, Some(single));
        assert_eq!(px.kind, GraphKind::Prefill);
        assert_eq!(px.token_capacity, 512);
        let fx = Fence(s.submitted.0 + 1);
        s.commit(&px, fx).unwrap();
        s.advance_to(s.now_ns + 10 * MS).unwrap();
        let rx = completion_records(&s, &px, fx, 0);
        s.complete(fx, &rx, gpu_time(10 * MS)).unwrap();
    }

    // Step the active decoder steadily for 1,000 ms so the decoder stays at
    // steady-state delivery fairness while `single` accumulates waiting age.
    for _ in 0..100 {
        let dp = s.phase_plan(GraphKind::Decode, None);
        assert_eq!(dp.kind, GraphKind::Decode);
        let df = Fence(s.submitted.0 + 1);
        s.commit(&dp, df).unwrap();
        s.advance_to(s.now_ns + 10 * MS).unwrap();
        let dr = completion_records(&s, &dp, df, 1);
        s.complete(df, &dr, gpu_time(10 * MS)).unwrap();
    }
    {
        let _scope = s.checkpoint_planning_scope();
        let req = s.request(single).unwrap();
        let consumed = req.consumed_tokens as usize;
        let to_cut = 1534 - consumed;
        assert!(req.deferred_prefill);
        assert_eq!(consumed, 1024);
        assert_eq!(to_cut, 510);
        assert_eq!(req.prefix_tokens, 0);
        assert_eq!(s.estimated_checkpoint_cut(req), Some(1534));
        assert!(s.fits_single_prefill_from(req, req.admission_reused_tokens as usize));

        let (values, _, _) = s.lane_values(s.window_remaining().unwrap());
        let val = values[req.handle.slot as usize];
        assert!(val.first_output_value > 0.0);

        let boosted = s.lane_value_for_tokens_within(
            req,
            GraphKind::TerminalPrefill,
            1,
            to_cut,
            0,
            18 * MS,
            val,
        );
        let expected_boosted =
            val.prefill_token * to_cut as f64 + val.first_output_value * (1534.0 / 1536.0);
        let unboosted = val.prefill_within(to_cut, req.initial_prefill_tokens(), false);
        assert!(
            (boosted - expected_boosted).abs() < 1e-9,
            "expected reconciled credit {expected_boosted}, got {boosted}"
        );
        assert!(
            boosted > unboosted + 0.5 * val.first_output_value,
            "reconciled credit must exceed chunk-only credit ({boosted} vs {unboosted})"
        );

        // Case 3: Non-terminal Prefill chunk stopping strictly before cut (end < 1534)
        // must NOT receive the reconciled boost.
        let non_terminal_val = s.lane_value_for_tokens_within(
            req,
            GraphKind::Prefill,
            1,
            256,
            0,
            8 * MS,
            val,
        );
        let expected_partial =
            val.prefill_within(256, req.initial_prefill_tokens(), false);
        assert!(
            (non_terminal_val - expected_partial).abs() < 1e-9,
            "non-terminal Prefill before cut must not receive reconciled boost: {non_terminal_val} vs {expected_partial}"
        );
    }

    // Verify real planner selects TerminalPrefill(512) landing on cut=1534 over Prefill(256)
    // and over the active decoder under waiting age.
    let chosen = s.plan().unwrap();
    assert_eq!(chosen.kind, GraphKind::TerminalPrefill);
    assert_eq!(chosen.token_capacity, 512);
    assert_eq!(chosen.lanes[0].request, single);
    assert_eq!(chosen.lanes[0].tokens, 510);

    // Case 2: Multi-chunk prompt exceeding max_terminal at admission (3072 > 2048) with
    // interior RetentionRole::Anchor at 3070 must NOT receive the reconciled boost even
    // after deferred_prefill == true and remaining tokens drop <= max_terminal.
    let multi = s
        .admit(RequestSpec {
            prompt: vec![22; 3072],
            message_boundaries: vec![3070],
            conditioning: vec![],
            max_new_tokens: 64,
            grammar_constrained: false,
            prompt_logprobs: false,
            prefill_only: false,
            growable_output: false,
            preserve_message_anchor: false,
            cache_write_policy: Default::default(),
        })
        .unwrap();
    initialize(&mut s, multi);
    while 3070 - s.request(multi).unwrap().consumed_tokens as usize > 512 {
        let pm = s.phase_plan(GraphKind::Prefill, Some(multi));
        assert_eq!(pm.kind, GraphKind::Prefill);
        let fm = Fence(s.submitted.0 + 1);
        s.commit(&pm, fm).unwrap();
        s.advance_to(s.now_ns + 10 * MS).unwrap();
        let rm = completion_records(&s, &pm, fm, 0);
        s.complete(fm, &rm, gpu_time(10 * MS)).unwrap();
    }
    s.advance_to(s.now_ns + 1200 * MS).unwrap();
    {
        let _scope = s.checkpoint_planning_scope();
        let req = s.request(multi).unwrap();
        let to_cut = 3070 - req.consumed_tokens as usize;
        assert!(req.deferred_prefill);
        assert_eq!(s.estimated_checkpoint_cut(req), Some(3070));
        assert!(!s.fits_single_prefill_from(req, req.admission_reused_tokens as usize));
        let (values, _, _) = s.lane_values(s.window_remaining().unwrap());
        let val = values[req.handle.slot as usize];
        assert!(val.first_output_value > 0.0);
        let actual = s.lane_value_for_tokens_within(
            req,
            GraphKind::TerminalPrefill,
            1,
            to_cut,
            0,
            18 * MS,
            val,
        );
        let expected = val.prefill_within(to_cut, req.initial_prefill_tokens(), false);
        assert!(
            (actual - expected).abs() < 1e-9,
            "multi-chunk prompt (> max_terminal at admission) must not get reconciled boost: {actual} vs {expected}"
        );
    }

    // Case 4a: TerminalPrefill with !deferred_prefill stopping at interior cut=1534 is unchanged.
    let fresh_cut = s
        .admit(RequestSpec {
            prompt: vec![33; 1536],
            message_boundaries: vec![1534],
            conditioning: vec![],
            max_new_tokens: 64,
            grammar_constrained: false,
            prompt_logprobs: false,
            prefill_only: false,
            growable_output: false,
            preserve_message_anchor: false,
            cache_write_policy: Default::default(),
        })
        .unwrap();
    initialize(&mut s, fresh_cut);
    s.advance_to(s.now_ns + 500 * MS).unwrap();
    {
        let _scope = s.checkpoint_planning_scope();
        let req = s.request(fresh_cut).unwrap();
        assert!(!req.deferred_prefill);
        assert_eq!(s.estimated_checkpoint_cut(req), Some(1534));
        let (values, _, _) = s.lane_values(s.window_remaining().unwrap());
        let val = values[req.handle.slot as usize];
        assert!(val.first_output_value > 0.0);
        let actual = s.lane_value_for_tokens_within(
            req,
            GraphKind::TerminalPrefill,
            1,
            1534,
            0,
            130 * MS,
            val,
        );
        let expected = val.prefill_within(1534, req.initial_prefill_tokens(), false);
        assert!(
            (actual - expected).abs() < 1e-9,
            "!deferred_prefill TerminalPrefill at cut must remain unchanged: {actual} vs {expected}"
        );
    }

    // Case 4b: Deferred TerminalPrefill reaching prompt_tokens (first_output == true, no interior cut)
    // is unchanged and already credits full 1.0 * first_output_value + output_token.
    let no_cut = add(&mut s, 44, 1536, 64);
    initialize(&mut s, no_cut);
    let pn = s.phase_plan(GraphKind::Prefill, Some(no_cut));
    assert_eq!(pn.kind, GraphKind::Prefill);
    let fn0 = Fence(s.submitted.0 + 1);
    s.commit(&pn, fn0).unwrap();
    s.advance_to(s.now_ns + 10 * MS).unwrap();
    let rn0 = completion_records(&s, &pn, fn0, 0);
    s.complete(fn0, &rn0, gpu_time(10 * MS)).unwrap();
    s.advance_to(s.now_ns + 500 * MS).unwrap();
    {
        let _scope = s.checkpoint_planning_scope();
        let req = s.request(no_cut).unwrap();
        let remaining = req.prompt_tokens - req.consumed_tokens as usize;
        assert!(req.deferred_prefill);
        assert!(s.estimated_checkpoint_cut(req).is_none_or(|cut| cut == req.prompt_tokens));
        let (values, _, _) = s.lane_values(s.window_remaining().unwrap());
        let val = values[req.handle.slot as usize];
        assert!(val.first_output_value > 0.0);
        let actual = s.lane_value_for_tokens_within(
            req,
            GraphKind::TerminalPrefill,
            1,
            remaining,
            0,
            45 * MS,
            val,
        );
        let expected = val.prefill_within(remaining, req.initial_prefill_tokens(), true);
        assert!(
            (actual - expected).abs() < 1e-9,
            "first_output == true TerminalPrefill must remain unchanged: {actual} vs {expected}"
        );
    }
}

#[test]
fn mixed_candidates_price_fill_and_kv_context_per_prompt_and_decode_only() {
    let mut s = mixed_engine(4, false, &[(4, 1, 2048, 2 * MS)]);
    throughput_only(&mut s);

    // Train Mixed(4, 1, 2048) with distinct decode-only (1 ms), full shallow (2 ms),
    // and deep-context full (6 ms at 32k) observations so Mixed beats separate graphs.
    let observe_mixed = |s: &mut RequestScheduler, prompt: Option<(usize, u64)>, ns: u64| {
        let step = ScheduledStep {
            draft_tokens: 0,
            kind: GraphKind::Mixed,
            batch_capacity: 4,
            token_capacity: 1,
            packed_token_capacity: 0,
            mixed: Some(MixedStep {
                prefill_capacity: 2048,
                prefill_row: prompt.map(|_| 0),
                speculative: false,
            }),
            lanes: match prompt {
                Some((tokens, start_position)) => vec![
                    ScheduledLane {
                        request: RequestHandle { slot: 0, generation: 1 },
                        start_position,
                        tokens,
                    },
                    ScheduledLane {
                        request: RequestHandle { slot: 1, generation: 1 },
                        start_position: 128,
                        tokens: 1,
                    },
                ],
                None => vec![ScheduledLane {
                    request: RequestHandle { slot: 1, generation: 1 },
                    start_position: 128,
                    tokens: 1,
                }],
            },
            requires_feedback: true,
        };
        s.costs.observe(&step, gpu_time(ns));
    };
    s.advance_to(s.now_ns + s.policy.estimate_ttl_ns + 1).unwrap();
    observe_mixed(&mut s, None, MS);
    observe_mixed(&mut s, Some((2048, 0)), 2 * MS);
    observe_mixed(&mut s, Some((2048, 32_768)), 6 * MS);

    // Two prefillers with identical 2048-token chunk work: `deep` is at 32k KV context (6 ms)
    // while `shallow` is at 0 KV context (2 ms), paired with an active decoder.
    let d = add(&mut s, 1, 64, 1024);
    ready(&mut s, &[d]);
    let deep = add(&mut s, 2, 40_000, 128);
    let shallow = add(&mut s, 3, 4096, 128);
    initialize(&mut s, deep);
    initialize(&mut s, shallow);
    s.request_mut(deep).unwrap().consumed_tokens = 32_768;
    s.request_mut(deep).unwrap().scheduled_consumed = 32_768;

    let plan = s.plan().unwrap();
    assert_eq!(plan.kind, GraphKind::Mixed);
    let prefill_row = plan.mixed.as_ref().unwrap().prefill_row.unwrap();
    // Shallow prompt (2 ms) yields strictly higher value-rate than deep prompt (6 ms).
    assert_eq!(plan.lanes[prefill_row].request, shallow);
    let est = plan.estimated_duration_ns();
    assert!((est as i64 - (2 * MS) as i64).abs() < 100_000, "est={est}");
    assert_eq!(s.estimated_duration_ns(&plan), Some(est));
}

#[test]
fn zero_fill_only_mixed_model_does_not_inflate_prefill_service_rates() {
    let mut s = mixed_engine(4, false, &[(4, 1, 2048, 700 * MS)]);
    throughput_only(&mut s);

    // Expire startup seed and record only a fast zero-fill (decode-only) Mixed observation (1 ms),
    // which would otherwise report 2048 tok/ms (~33x above mixed_engine's ~62 tok/ms prefill rate).
    let prompt = add(&mut s, 1, 4096, 128);
    initialize(&mut s, prompt);
    let baseline_rate = s.service_rates(s.request(prompt).unwrap()).0.unwrap();
    assert!(baseline_rate < 100.0, "baseline_rate={baseline_rate}");

    s.advance_to(s.now_ns + s.policy.estimate_ttl_ns + 1).unwrap();
    let decode_only_step = ScheduledStep {
        draft_tokens: 0,
        kind: GraphKind::Mixed,
        batch_capacity: 4,
        token_capacity: 1,
        packed_token_capacity: 0,
        mixed: Some(MixedStep {
            prefill_capacity: 2048,
            prefill_row: None,
            speculative: false,
        }),
        lanes: vec![ScheduledLane {
            request: RequestHandle { slot: 0, generation: 1 },
            start_position: 128,
            tokens: 1,
        }],
        requires_feedback: true,
    };
    s.costs.observe(&decode_only_step, gpu_time(MS));

    assert_eq!(s.costs.mixed_duration(4, 1, 2048, 0, 0), Some(MS));
    assert_eq!(s.costs.mixed_duration(4, 1, 2048, 2048, 0), Some(0));
    let after_rate = s.service_rates(s.request(prompt).unwrap()).0.unwrap();
    assert!(
        (after_rate - baseline_rate).abs() < 1e-6,
        "zero_fill-only Mixed model must not inflate prefill service_rates: before={baseline_rate}, after={after_rate}"
    );
}

#[test]
fn waiting_init_prices_each_decoding_lane_curve_once_per_candidate_pass() {
    let shapes = [
        (2, 3, 128, 2 * MS),
        (4, 3, 256, 3 * MS),
        (8, 8, 512, 4 * MS),
    ];
    let mut s = mixed_engine(8, true, &shapes);
    let decoders: Vec<_> = (0..4).map(|id| add(&mut s, id, 64, 128)).collect();
    ready(&mut s, &decoders);
    let _waiting_init = add(&mut s, 99, 128, 128);

    let (values, age, _) = s.lane_values(0);
    let mut candidates = Vec::new();
    super::rounds::CURVE_EVALUATIONS.set(0);
    s.candidates(&mut candidates, &values, age);
    let evaluations = super::rounds::CURVE_EVALUATIONS.get();

    assert!(candidates.iter().any(|c| c.kind == GraphKind::Init));
    assert!(candidates.iter().any(|c| c.kind == GraphKind::Speculative));
    assert!(candidates.iter().any(|c| c.kind == GraphKind::Mixed));
    assert_eq!(
        evaluations,
        decoders.len(),
        "each decoding lane's powered curve must be evaluated once per candidate pass"
    );
}

#[test]
fn mixed_candidates_price_each_decoding_lane_curve_once_per_call() {
    let shapes = [
        (2, 1, 64, MS),
        (2, 3, 128, 2 * MS),
        (4, 3, 256, 3 * MS),
        (8, 8, 512, 4 * MS),
    ];
    let mut s = mixed_engine(8, true, &shapes);
    let decoders: Vec<_> = (0..4).map(|id| add(&mut s, id, 64, 128)).collect();
    ready(&mut s, &decoders);
    let prefill = add(&mut s, 99, 256, 128);
    initialize(&mut s, prefill);

    let (values, age, _) = s.lane_values(0);
    for optimistic in [false, true] {
        let mut candidates = Vec::new();
        super::rounds::CURVE_EVALUATIONS.set(0);
        s.mixed_candidates(&mut candidates, &values, age, optimistic);
        let evaluations = super::rounds::CURVE_EVALUATIONS.get();

        assert!(candidates.len() >= shapes.len());
        assert_eq!(
            evaluations,
            decoders.len(),
            "mixed_candidates(optimistic={optimistic}) must evaluate each decoding lane's powered curve once per call"
        );
    }
}

#[test]
fn decode_only_candidate_pass_builds_no_forecast_curve() {
    let shapes = [(2, 1, 128, 2 * MS), (4, 1, 256, 3 * MS)];
    let mut s = mixed_engine(8, false, &shapes);
    let decoders: Vec<_> = (0..4).map(|id| add(&mut s, id, 64, 128)).collect();
    ready(&mut s, &decoders);
    let _waiting_init = add(&mut s, 99, 128, 128);

    let (values, age, _) = s.lane_values(0);
    let mut candidates = Vec::new();
    super::rounds::CURVE_EVALUATIONS.set(0);
    s.candidates(&mut candidates, &values, age);

    assert!(candidates.iter().any(|c| c.kind == GraphKind::Decode));
    assert!(candidates.iter().any(|c| c.kind == GraphKind::Init));
    assert_eq!(
        super::rounds::CURVE_EVALUATIONS.get(),
        0,
        "decode-only candidate pricing must not build speculative forecast curves"
    );
}

#[test]
fn cached_lane_pricing_matches_uncached_for_unit_and_fractional_alpha() {
    let shapes = [
        (2, 1, 64, MS),
        (2, 3, 128, 2 * MS),
        (3, 3, 192, 2_500_000),
        (4, 3, 256, 3 * MS),
        (8, 8, 512, 4 * MS),
    ];
    let candidate_key = |c: &Candidate| {
        (
            c.kind,
            c.mask,
            c.batch,
            c.capacity,
            c.packed_token_capacity,
            c.prefill_capacity,
            c.prefill_slot,
            c.duration_ns,
            c.rate.duration_ns,
            c.rate.score.to_bits(),
        )
    };
    for alpha in [1.0, 0.6] {
        let mut s = mixed_engine(8, true, &shapes);
        s.configure_policy(PolicyConfig {
            adaptive_verification_alpha: alpha,
            ..s.policy.clone()
        })
        .unwrap();
        // Two decoding lanes with distinct observations and two identical lanes to exercise ties.
        let wide_decoders: Vec<_> = (0..4).map(|id| add(&mut s, id, 64, 128)).collect();
        // A decoding lane with one output token remaining has speculative width 1.
        let last_token_decoder = add(&mut s, 10, 64, 2);
        let mut all_decoders = wide_decoders.clone();
        all_decoders.push(last_token_decoder);
        ready(&mut s, &all_decoders);
        for (idx, &handle) in wide_decoders.iter().enumerate() {
            let accepted = match idx {
                0 => 5,
                1 => 1,
                _ => 3, // Slots 2 and 3 share identical observations and values.
            };
            let req = s.request_mut(handle).unwrap();
            req.acceptance
                .observe(req.generated_tokens, 7, accepted, true, None);
        }
        let prefill = add(&mut s, 20, 256, 128);
        initialize(&mut s, prefill);
        let _waiting_init = add(&mut s, 30, 128, 128);

        let (values, age, _) = s.lane_values(0);
        let mut curves = super::policy::CurveCache::new(false);
        for &handle in &all_decoders {
            let slot = handle.slot as usize;
            let r = s.request(handle).unwrap();
            let mut ordinary_reference_curve = Vec::new();
            for optimistic in [false, true] {
                let reference_curve: Vec<f64> = s
                    .speculative_curve(r, optimistic)
                    .into_iter()
                    .map(|p| p.powf(alpha))
                    .collect();
                assert_eq!(s.powered_curve(r, 1, optimistic), reference_curve);
                for width in [0usize, 1, 2, 4, 8] {
                    let expected = super::rounds::forecast_tokens(&reference_curve, width);
                    let actual = if optimistic {
                        s.optimistic_tokens(r, 1, width)
                    } else {
                        s.expected_speculative_tokens(r, 1, width)
                    };
                    assert_eq!(actual.to_bits(), expected.to_bits());
                }
                if !optimistic {
                    ordinary_reference_curve = reference_curve;
                }
            }
            for (kind, capacity) in [
                (GraphKind::Decode, 1),
                (GraphKind::Speculative, 1),
                (GraphKind::Speculative, 3),
                (GraphKind::Speculative, 8),
            ] {
                let tokens = if kind == GraphKind::Decode {
                    1
                } else {
                    s.speculative_tokens(r, capacity)
                };
                let cached =
                    s.cached_lane_value(r, kind, 1, capacity, 3 * MS, values[slot], &mut curves);
                let fresh_cache =
                    s.lane_value_for_tokens_within(r, kind, 1, tokens, 0, 3 * MS, values[slot]);
                let reference = values[slot].decode(
                    super::rounds::forecast_tokens(&ordinary_reference_curve, tokens),
                    3.0,
                );
                assert_eq!(cached.to_bits(), fresh_cache.to_bits());
                assert_eq!(cached.to_bits(), reference.to_bits());
            }
        }
        assert!(
            !curves.is_cached(last_token_decoder.slot as usize),
            "a lane with one remaining output token must not populate the curve cache"
        );

        let mut candidates = Vec::new();
        super::rounds::CURVE_EVALUATIONS.set(0);
        s.candidates(&mut candidates, &values, age);
        assert_eq!(
            super::rounds::CURVE_EVALUATIONS.get(),
            wide_decoders.len(),
            "only lanes with speculative width > 1 should evaluate a curve (alpha={alpha})"
        );
        // Repeated passes produce the exact same ordered candidate vector and selected winner.
        let mut repeat = Vec::new();
        s.candidates(&mut repeat, &values, age);
        let keys: Vec<_> = candidates.iter().map(candidate_key).collect();
        let repeat_keys: Vec<_> = repeat.iter().map(candidate_key).collect();
        assert_eq!(keys, repeat_keys);

        // Packed speculative candidates from the shared pass match standalone packed_round_candidates.
        let mut standalone_packed = Vec::new();
        s.packed_round_candidates(&mut standalone_packed, &values, age, false);
        let shared_packed: Vec<_> = candidates
            .iter()
            .filter(|c| c.kind == GraphKind::Speculative)
            .map(candidate_key)
            .collect();
        let standalone_packed_keys: Vec<_> =
            standalone_packed.iter().map(candidate_key).collect();
        assert_eq!(shared_packed, standalone_packed_keys);

        // Verify every Mixed candidate (both ordinary and optimistic) reuses its curve cache
        // and matches uncached pricing bit-for-bit.
        for optimistic in [false, true] {
            let mut mixed = Vec::new();
            super::rounds::CURVE_EVALUATIONS.set(0);
            s.mixed_candidates(&mut mixed, &values, age, optimistic);
            assert_eq!(
                super::rounds::CURVE_EVALUATIONS.get(),
                wide_decoders.len(),
                "mixed_candidates(optimistic={optimistic}, alpha={alpha}) must evaluate only wide decoders once"
            );
            if !optimistic {
                let shared_mixed: Vec<_> = candidates
                    .iter()
                    .filter(|c| c.kind == GraphKind::Mixed)
                    .map(candidate_key)
                    .collect();
                let direct_mixed: Vec<_> = mixed.iter().map(candidate_key).collect();
                assert_eq!(shared_mixed, direct_mixed);
            }
            for c in &mixed {
                let mut expected = 0.0;
                for slot in super::policy::bits(c.mask) {
                    let r = s.slots[slot].request.as_ref().unwrap();
                    if c.prefill_slot == Some(slot) {
                        expected += s.lane_value_for_tokens_within(
                            r,
                            GraphKind::Prefill,
                            c.batch,
                            s.prefill_work(r, c.prefill_capacity),
                            0,
                            c.duration_ns,
                            values[slot],
                        );
                    } else {
                        let tokens = s.speculative_tokens(r, c.capacity);
                        let ref_curve: Vec<f64> = s
                            .speculative_curve(r, optimistic)
                            .into_iter()
                            .map(|p| p.powf(alpha))
                            .collect();
                        let expected_tokens = super::rounds::forecast_tokens(&ref_curve, tokens);
                        if optimistic {
                            assert_eq!(
                                s.optimistic_tokens(r, c.batch, tokens).to_bits(),
                                expected_tokens.to_bits()
                            );
                        }
                        expected +=
                            values[slot].decode(expected_tokens, c.duration_ns as f64 / 1e6);
                    }
                }
                let reference_rate = ValueRate::new(c.duration_ns, expected, age);
                assert_eq!(c.rate.score.to_bits(), reference_rate.score.to_bits());
            }
        }

        // Verify waiting Init continuation candidates and selected plan winner stay deterministic
        // and break ties between identical decoding lanes consistently toward the lower slot.
        let init_candidates: Vec<_> = candidates
            .iter()
            .filter(|c| c.kind == GraphKind::Init)
            .collect();
        assert!(!init_candidates.is_empty());
        let init_plan = s.phase_plan(GraphKind::Init, None);
        assert_eq!(init_plan.kind, GraphKind::Init);
        let best_init = init_candidates
            .iter()
            .max_by(|a, b| a.rate.compare(b.rate))
            .unwrap();
        assert_eq!(
            init_plan.selection_value_rate.to_bits(),
            best_init.rate.score.to_bits()
        );
        // Batch-3 Mixed with a prompt leaves two decoder slots: slot 0 wins first, and
        // the tie between identical slots 2 and 3 breaks toward lower slot 2.
        let tied_mixed = candidates
            .iter()
            .find(|c| {
                c.kind == GraphKind::Mixed
                    && c.batch == 3
                    && c.capacity == 3
                    && c.prefill_slot == Some(prefill.slot as usize)
            })
            .unwrap();
        let slot0 = wide_decoders[0].slot as usize;
        let slot2 = wide_decoders[2].slot as usize;
        let slot3 = wide_decoders[3].slot as usize;
        assert_ne!(tied_mixed.mask & (1 << slot0), 0);
        assert_ne!(tied_mixed.mask & (1 << slot2), 0);
        assert_eq!(tied_mixed.mask & (1 << slot3), 0);

        // Optimistic packed candidates and acceptance_probe share one optimistic curve cache
        // across packed and mixed pricing without mixing curve modes.
        let mut opt_packed = Vec::new();
        super::rounds::CURVE_EVALUATIONS.set(0);
        s.packed_round_candidates(&mut opt_packed, &values, age, true);
        assert!(!opt_packed.is_empty());
        assert_eq!(
            super::rounds::CURVE_EVALUATIONS.get(),
            wide_decoders.len(),
            "optimistic packed_round_candidates must evaluate only wide decoders once (alpha={alpha})"
        );
        let ordinary_winner = *candidates
            .iter()
            .max_by(|a, b| a.rate.compare(b.rate))
            .unwrap();
        super::rounds::CURVE_EVALUATIONS.set(0);
        let _probe = s.acceptance_probe(ordinary_winner, &values, age);
        assert_eq!(
            super::rounds::CURVE_EVALUATIONS.get(),
            wide_decoders.len(),
            "acceptance_probe must share one optimistic curve cache across packed and mixed pricing (alpha={alpha})"
        );
        let winner = s.plan().unwrap();
        let winner_repeat = s.plan().unwrap();
        assert_eq!(
            (
                winner.kind,
                winner.batch_capacity,
                winner.token_capacity,
                winner.selection_value_rate.to_bits(),
            ),
            (
                winner_repeat.kind,
                winner_repeat.batch_capacity,
                winner_repeat.token_capacity,
                winner_repeat.selection_value_rate.to_bits(),
            )
        );
    }
}

#[test]
fn packed_prefill_burst_beats_solo_preserves_isolation_and_respects_budget() {
    use crate::execution::GraphDescriptor;
    let limits = SchedulerLimits {
        max_active: 8,
        request_slots: 8,
        max_sequence_tokens: 4096,
        prefill_chunk_size: 1024,
        pages: 2048,
        snapshots: 64,
    };
    let caps = SchedulerCapabilities {
        completion_token_capacity: 8,
        vocabulary: 32000,
        page_tokens: 64,
        vision: crate::model::VisionCapabilities {
            feature_slots: 4,
            features_per_request: 256,
            max_images: 4,
            patches_per_feature: 1,
            patch_capacities: vec![64],
            patch_features: 0,
        },
        extra_features_per_image: 0,
        draft_pages_per_request: 0,
        completion_inputs: vec![],
        async_grammar_graphs: vec![],
        speculative_allocations: vec![],
        core_parameters: vec![],
        state_rows_per_request: Some(1),
    };
    let mut graphs = vec![];
    for batch in [1usize, 4, 8] {
        for kind in [
            GraphKind::Init,
            GraphKind::Restore,
            GraphKind::Snapshot,
            GraphKind::Resume,
            GraphKind::Decode,
        ] {
            graphs.push(GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
                name: format!("{kind:?}-{batch}"),
                kind,
                sampling_mode: SamplingMode::General,
                handle: 1,
                batch_capacity: batch,
                token_capacity: 1,
                prefill_capacity: 0,
                packed_token_capacity: 0,
                draft_tokens: 0,
                confidence_width: 0,
                estimated_duration_ns: 0,
                input_bindings: vec![],
                tuned_bindings: vec![],
            });
        }
    }
    for cap in [128usize, 256, 512, 1024] {
        for kind in [GraphKind::Prefill, GraphKind::TerminalPrefill, GraphKind::ScoredPrefill] {
            graphs.push(GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
                name: format!("{kind:?}-1-{cap}"),
                kind,
                sampling_mode: SamplingMode::General,
                handle: 1,
                batch_capacity: 1,
                token_capacity: cap,
                prefill_capacity: 0,
                packed_token_capacity: 0,
                draft_tokens: 0,
                confidence_width: 0,
                estimated_duration_ns: 0,
                input_bindings: vec![],
                tuned_bindings: vec![],
            });
        }
    }
    graphs.push(GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
        name: "vision-1-64".into(),
        kind: GraphKind::Vision,
        sampling_mode: SamplingMode::General,
        handle: 1,
        batch_capacity: 1,
        token_capacity: 64,
        prefill_capacity: 0,
        packed_token_capacity: 0,
        draft_tokens: 0,
        confidence_width: 0,
        estimated_duration_ns: 0,
        input_bindings: vec![],
        tuned_bindings: vec![],
    });
    let packed_shapes = [
        (GraphKind::TerminalPrefill, 4, 128, 512),
        (GraphKind::TerminalPrefill, 4, 256, 512),
        (GraphKind::TerminalPrefill, 8, 128, 1024),
    ];
    for (kind, batch, width, packed) in packed_shapes {
        graphs.push(GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
            name: format!("{kind:?}-{batch}-{width}-{packed}"),
            kind,
            sampling_mode: SamplingMode::General,
            handle: 1,
            batch_capacity: batch,
            token_capacity: width,
            prefill_capacity: 0,
            packed_token_capacity: packed,
            draft_tokens: 0,
            confidence_width: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
        });
    }

    let make = || {
        let mut s = RequestScheduler::new([0; 32], limits, caps.clone()).unwrap();
        s.prefill_graphs(&[128, 256, 512, 1024]).unwrap();
        s.terminal_prefill_graphs(&[128, 256, 512, 1024]).unwrap();
        s.scored_prefill_graphs(&[128, 256, 512, 1024]).unwrap();
        s.packed_prefill_graphs(&packed_shapes).unwrap();
        s.measured_graph_durations(&graphs).unwrap();
        for batch in [1, 4, 8] {
            for kind in [
                GraphKind::Init,
                GraphKind::Restore,
                GraphKind::Snapshot,
                GraphKind::Resume,
                GraphKind::Decode,
            ] {
                set_cost(&mut s, kind, batch, 1, MS);
            }
        }
        set_cost(&mut s, GraphKind::Vision, 1, 64, 2 * MS);
        for cap in [128, 256, 512, 1024] {
            let ns = (cap as u64 / 128) * 5 * MS;
            set_cost(&mut s, GraphKind::Prefill, 1, cap, ns);
            set_cost(&mut s, GraphKind::TerminalPrefill, 1, cap, ns);
            set_cost(&mut s, GraphKind::ScoredPrefill, 1, cap, ns);
        }
        for &(kind, batch, width, packed) in &packed_shapes {
            let step = ScheduledStep {
                draft_tokens: 0,
                kind,
                batch_capacity: batch,
                token_capacity: width,
                packed_token_capacity: packed,
                mixed: None,
                lanes: vec![],
                requires_feedback: true,
            };
            s.costs.set_measured(&step, 7 * MS);
        }
        s
    };

    // 1. Solo prompt stays on B == 1 even when packed shapes are faster per token.
    {
        let mut s = make();
        let h = add(&mut s, 1, 96, 16);
        initialize(&mut s, h);
        let plan = s.plan().unwrap();
        assert_eq!(plan.batch_capacity, 1);
        assert_eq!(plan.packed_token_capacity, 0);
        assert_eq!(plan.lanes.len(), 1);
    }

    // 2. Concurrent burst of 4 short prompts packs into TerminalPrefill(4, 128, 512),
    //    and Init(4) batches them first via continuation valuation.
    {
        let mut s = make();
        let handles: Vec<_> = (0..4).map(|i| add(&mut s, 10 + i, 96, 16)).collect();
        let init_plan = s.plan().unwrap();
        assert_eq!(init_plan.kind, GraphKind::Init);
        assert_eq!(init_plan.lanes.len(), 4);
        let f1 = Fence(s.submitted.0 + 1);
        s.commit(&init_plan, f1).unwrap();
        let r1 = completion_records(&s, &init_plan, f1, 0);
        s.complete(f1, &r1, gpu_time(MS)).unwrap();

        let plan = s.plan().unwrap();
        assert_eq!(plan.kind, GraphKind::TerminalPrefill);
        assert_eq!(plan.batch_capacity, 4);
        assert_eq!(plan.token_capacity, 128);
        assert_eq!(plan.packed_token_capacity, 512);
        assert_eq!(plan.lanes.len(), 4);
        assert!(plan.lanes.iter().all(|l| l.tokens == 96));

        let f2 = Fence(s.submitted.0 + 1);
        s.commit(&plan, f2).unwrap();
        let r2 = completion_records(&s, &plan, f2, 77);
        let tokens = s.complete(f2, &r2, gpu_time(7 * MS)).unwrap();
        assert_eq!(tokens.len(), 4);
        for h in handles {
            let req = s.request(h).unwrap();
            assert!(
                matches!(req.phase, RequestPhase::Decode | RequestPhase::Snapshot),
                "unexpected phase {:?} after packed terminal prefill",
                req.phase
            );
            assert_eq!(req.consumed_tokens, 96);
        }
    }

    // 3. Mixed finishing + continuing lanes: lanes 0 (64) & 2 (96) finish while lane 1 (300)
    //    advances to 256 in (4, 256, 512) and remains in Prefill.
    {
        let mut s = make();
        let h0 = add(&mut s, 20, 64, 16);
        let h1 = add(&mut s, 21, 300, 16);
        let h2 = add(&mut s, 22, 96, 16);
        for h in [h0, h1, h2] {
            initialize(&mut s, h);
        }
        let plan = s.plan().unwrap();
        assert_eq!(plan.kind, GraphKind::TerminalPrefill);
        assert_eq!(plan.batch_capacity, 4);
        assert_eq!(plan.token_capacity, 256);
        assert_eq!(plan.packed_token_capacity, 512);
        assert_eq!(plan.lanes.len(), 3);
        let by_handle = |h| plan.lanes.iter().find(|l| l.request == h).unwrap().tokens;
        assert_eq!((by_handle(h0), by_handle(h1), by_handle(h2)), (64, 256, 96));

        let f = Fence(s.submitted.0 + 1);
        s.commit(&plan, f).unwrap();
        let mut recs = completion_records(&s, &plan, f, 42);
        // Lane 1 did not reach prompt_tokens (256 < 300), so no generated token.
        recs[h1.slot as usize].generated_tokens = 0;
        recs[h1.slot as usize].token_id = -1;
        let tokens = s.complete(f, &recs, gpu_time(7 * MS)).unwrap();
        assert_eq!(tokens.len(), 2);
        assert!(matches!(
            s.request(h0).unwrap().phase,
            RequestPhase::Decode | RequestPhase::Snapshot
        ));
        assert_eq!(s.request(h1).unwrap().phase, RequestPhase::Prefill);
        assert_eq!(s.request(h1).unwrap().consumed_tokens, 256);
        assert!(matches!(
            s.request(h2).unwrap().phase,
            RequestPhase::Decode | RequestPhase::Snapshot
        ));
    }

    // 4. Budget constraint B*W > P: 4 prompts of 200 tokens with (4, 256, 512) must keep sum <= 512.
    {
        let mut s = make();
        for i in 0..4 {
            let h = add(&mut s, 30 + i, 200, 16);
            initialize(&mut s, h);
        }
        let plan = s.plan().unwrap();
        assert_eq!(plan.kind, GraphKind::TerminalPrefill);
        assert!(plan.batch_capacity >= 2);
        let sum: usize = plan.lanes.iter().map(|l| l.tokens).sum();
        assert!(sum <= plan.packed_token_capacity);
        assert!(plan.lanes.iter().all(|l| l.tokens <= plan.token_capacity));
    }

    // 5. Vision and prompt_logprobs requests are excluded from B >= 2 packed prefill.
    {
        let mut s = make();
        let t0 = add(&mut s, 40, 96, 16);
        let t1 = add(&mut s, 41, 96, 16);
        let scored = s
            .admit(RequestSpec {
                prompt: (1..=96).collect(),
                message_boundaries: vec![],
                conditioning: vec![],
                max_new_tokens: 16,
                grammar_constrained: false,
                prompt_logprobs: true,
                prefill_only: false,
                growable_output: false,
                preserve_message_anchor: false,
                cache_write_policy: Default::default(),
            })
            .unwrap();
        let vision = add(&mut s, 42, 96, 16);
        for h in [t0, t1, scored, vision] {
            initialize(&mut s, h);
        }
        s.request_mut(vision).unwrap().image_slot = Some(0);

        let plan = s.plan().unwrap();
        assert_eq!(plan.kind, GraphKind::TerminalPrefill);
        assert_eq!(plan.batch_capacity, 4);
        assert_eq!(plan.lanes.len(), 2);
        assert!(plan.lanes.iter().all(|l| l.request == t0 || l.request == t1));
    }

    // 6. Unmeasured discovery: prune_padding drops oversized (8, 128, 1024) in favor of (4, 128, 512)
    //    when 4 short prompts fit cleanly in (4, 128, 512).
    {
        let mut s = RequestScheduler::new([0; 32], limits, caps.clone()).unwrap();
        s.prefill_graphs(&[128, 256, 512, 1024]).unwrap();
        s.terminal_prefill_graphs(&[128, 256, 512, 1024]).unwrap();
        s.packed_prefill_graphs(&packed_shapes).unwrap();
        s.measured_graph_durations(&graphs).unwrap();
        for batch in [1, 4, 8] {
            set_cost(&mut s, GraphKind::Init, batch, 1, MS);
            set_cost(&mut s, GraphKind::Decode, batch, 1, MS);
        }
        for cap in [128, 256, 512, 1024] {
            set_cost(&mut s, GraphKind::Prefill, 1, cap, 5 * MS);
            set_cost(&mut s, GraphKind::TerminalPrefill, 1, cap, 5 * MS);
        }
        for i in 0..4 {
            let h = add(&mut s, 60 + i, 96, 16);
            initialize(&mut s, h);
        }
        let plan = s.plan().unwrap();
        assert_eq!(plan.kind, GraphKind::TerminalPrefill);
        assert_eq!(plan.batch_capacity, 4);
        assert_eq!(plan.token_capacity, 128);
        assert_eq!(plan.packed_token_capacity, 512);
        assert_eq!(plan.lanes.len(), 4);
    }

    // 7. Continuation cohort selection reserves a promoted lane so higher-value ready lanes
    //    cannot crowd out promoted lanes and spuriously drop the packed continuation.
    {
        let offers = [
            (0, 64, 500.0, false),
            (1, 64, 400.0, false),
            (2, 64, 100.0, true),
        ];
        let choice = RequestScheduler::select_packed_prefill_cohort(&offers, 2, 128, Some(1))
            .expect("promoted lane must be reserved instead of crowded out by ready lanes");
        assert_eq!(choice.promoted_count(), 1);
        assert_eq!(choice.promoted_mask, 1u64 << 2);
        assert_eq!(choice.mask, (1u64 << 0) | (1u64 << 2));
        assert_eq!(choice.selected(), 2);
    }

    // 8. Unpairable lanes (`work + min_other_work > packed`, including `W == P` and `B * W > P`)
    //    must not poison both greedy passes or steal the continuation seed slot.
    {
        // B * W > P: shape (2, 256, 320); A has highest total value AND highest density,
        // yet cannot pair with B or C (`256 + 160 > 320`).
        let offers_bw_gt_p = [
            (0, 256, 384.0, false),
            (1, 160, 160.0, false),
            (2, 160, 160.0, false),
        ];
        let choice = RequestScheduler::select_packed_prefill_cohort(&offers_bw_gt_p, 2, 320, None)
            .expect("pairable cohort {1, 2} must be selected when slot 0 is unpairable");
        assert_eq!(choice.mask, (1u64 << 1) | (1u64 << 2));
        assert_eq!(choice.total_work, 320);

        // W == P: shape (2, 256, 256); A fills the entire packed budget by itself (`work == packed`).
        let offers_w_eq_p = [
            (0, 256, 384.0, false),
            (1, 100, 100.0, false),
            (2, 100, 100.0, false),
        ];
        let choice = RequestScheduler::select_packed_prefill_cohort(&offers_w_eq_p, 2, 256, None)
            .expect("pairable cohort {1, 2} must be selected when slot 0 equals packed budget");
        assert_eq!(choice.mask, (1u64 << 1) | (1u64 << 2));
        assert_eq!(choice.total_work, 200);

        // Continuation mode (`promoted_limit = Some(1)`): a promoted lane that can only fit with
        // another promoted lane (not any ready lane) must not steal the seed slot from a promoted
        // lane that pairs with a ready lane.
        let offers_cont = [
            (0, 200, 1000.0, true),
            (1, 50, 50.0, true),
            (2, 100, 100.0, false),
        ];
        let choice = RequestScheduler::select_packed_prefill_cohort(&offers_cont, 2, 256, Some(1))
            .expect("pairable promoted lane 1 must seed cohort with ready lane 2");
        assert_eq!(choice.promoted_mask, 1u64 << 1);
        assert_eq!(choice.mask, (1u64 << 1) | (1u64 << 2));
        assert_eq!(choice.total_work, 150);

        // Continuation mode (`promoted_limit = Some(2)`): an unpairable promoted lane (`work == P`)
        // must not steal the seed slot from a pairable promoted lane.
        let offers_cont2 = [
            (0, 256, 512.0, true),
            (1, 160, 160.0, true),
            (2, 160, 160.0, false),
        ];
        let choice = RequestScheduler::select_packed_prefill_cohort(&offers_cont2, 2, 320, Some(2))
            .expect("pairable promoted lane 1 must seed cohort when promoted lane 0 is unpairable");
        assert_eq!(choice.promoted_mask, 1u64 << 1);
        assert_eq!(choice.mask, (1u64 << 1) | (1u64 << 2));
        assert_eq!(choice.total_work, 320);
    }
}

#[test]
fn mixed_step_captures_checkpoint_when_prefill_capacity_matches_terminal_prefill_catalog() {
    let mut s = mixed_engine(2, false, &[(2, 1, 512, 100_000)]);
    let mut graphs = super::tests::duration_graphs(2);
    for &cap in &[256usize, 512] {
        graphs.push(crate::execution::GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
            name: format!("terminal-prefill-{cap}"),
            kind: GraphKind::TerminalPrefill,
            sampling_mode: SamplingMode::General,
            handle: 1000 + cap,
            batch_capacity: 1,
            token_capacity: cap,
            prefill_capacity: 0,
            packed_token_capacity: 0,
            draft_tokens: 0,
            confidence_width: 0,
            estimated_duration_ns: 20 * MS,
            input_bindings: vec![],
            tuned_bindings: vec![],
        });
    }
    graphs.push(crate::execution::GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
        name: "mixed-2-512-1".into(),
        kind: GraphKind::Mixed,
        sampling_mode: SamplingMode::General,
        handle: 2000,
        batch_capacity: 2,
        token_capacity: 1,
        prefill_capacity: 512,
        packed_token_capacity: 0,
        draft_tokens: 0,
        confidence_width: 0,
        estimated_duration_ns: 100_000,
        input_bindings: vec![],
        tuned_bindings: vec![],
    });
    s.terminal_prefill_graphs(&[256, 512]).unwrap();
    s.mixed_graphs(&[(2, 1, 512)]).unwrap();
    s.measured_graph_durations(&graphs).unwrap();
    for batch in [1, 2] {
        set_cost(&mut s, GraphKind::Decode, batch, 1, 20 * MS);
    }
    for cap in [64, 128, 256, 512] {
        set_cost(&mut s, GraphKind::Prefill, 1, cap, 20 * MS);
    }
    for cap in [256, 512] {
        set_cost(&mut s, GraphKind::TerminalPrefill, 1, cap, 20 * MS);
    }
    throughput_only(&mut s);

    let decoder = add(&mut s, 1, 64, 1024);
    ready(&mut s, &[decoder]);

    let mut spec = super::tests::spec(512, 16);
    spec.message_boundaries = vec![512];
    let prompt = s.admit(spec).unwrap();
    initialize(&mut s, prompt);

    let plan = s.plan().unwrap();
    assert_eq!(plan.kind, GraphKind::Mixed);
    assert_eq!(plan.prefill_capacity(), 512);
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&plan, fence).unwrap();
    let records = completion_records(&s, &plan, fence, 77);
    s.complete(fence, &records, gpu_time(MS)).unwrap();
    assert_eq!(
        s.request(prompt).unwrap().phase,
        RequestPhase::Snapshot,
        "mixed step must capture endpoint checkpoint even when prefill_capacity is in terminal_prefill_catalog"
    );
}

#[test]
fn packed_prefill_resolves_storage_quoted_checkpoint_cuts_under_snapshot_pressure() {
    let set_packed_cost =
        |s: &mut RequestScheduler, kind: GraphKind, batch: usize, width: usize, packed: usize, ns: u64| {
            let step = ScheduledStep {
                draft_tokens: 0,
                kind,
                batch_capacity: batch,
                token_capacity: width,
                packed_token_capacity: packed,
                mixed: None,
                lanes: vec![],
                requires_feedback: true,
            };
            s.costs.set_measured(&step, ns);
        };
    let build_scheduler = |packed_shapes: &[(GraphKind, usize, usize, usize)]| {
        let mut s = engine(4, false);
        let terminal_caps = [64usize, 128, 256, 512];
        s.prefill_graphs(&terminal_caps).unwrap();
        s.terminal_prefill_graphs(&terminal_caps).unwrap();
        s.packed_prefill_graphs(packed_shapes).unwrap();
        let mut graphs = super::tests::duration_graphs(4);
        for g in &mut graphs {
            g.estimated_duration_ns = s
                .costs
                .duration(g.kind, g.batch_capacity, g.token_capacity)
                .unwrap();
        }
        for &cap in &terminal_caps {
            graphs.push(crate::execution::GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
                name: format!("terminal-prefill-1-{cap}"),
                kind: GraphKind::TerminalPrefill,
                sampling_mode: SamplingMode::General,
                handle: 1000 + cap,
                batch_capacity: 1,
                token_capacity: cap,
                prefill_capacity: 0,
                packed_token_capacity: 0,
                draft_tokens: 0,
                confidence_width: 0,
                estimated_duration_ns: 20 * MS,
                input_bindings: vec![],
                tuned_bindings: vec![],
            });
        }
        for &(kind, batch, width, packed) in packed_shapes {
            graphs.push(crate::execution::GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
                name: format!("{kind:?}-{batch}-{width}-{packed}"),
                kind,
                sampling_mode: SamplingMode::General,
                handle: 1,
                batch_capacity: batch,
                token_capacity: width,
                prefill_capacity: 0,
                packed_token_capacity: packed,
                draft_tokens: 0,
                confidence_width: 0,
                estimated_duration_ns: 0,
                input_bindings: vec![],
                tuned_bindings: vec![],
            });
        }
        s.measured_graph_durations(&graphs).unwrap();
        throughput_only(&mut s);
        s.policy.checkpoint_extra_work_fraction = 0.5;
        set_cost(&mut s, GraphKind::Snapshot, 1, 1, MS / 10);
        for cap in terminal_caps {
            let solo_ns = cap as u64 * 100_000;
            set_cost(&mut s, GraphKind::Prefill, 1, cap, solo_ns);
            set_cost(&mut s, GraphKind::TerminalPrefill, 1, cap, solo_ns);
        }
        s
    };

    // Case A: Under snapshot exhaustion, packed prefill drops the uncapturable 100-token
    // message cut and resizes from (2, 128, 256) to (2, 256, 512) to finish both prompts.
    {
        let packed_shapes = [
            (GraphKind::TerminalPrefill, 2, 128, 256),
            (GraphKind::TerminalPrefill, 2, 256, 512),
        ];
        let mut s = build_scheduler(&packed_shapes);
        set_packed_cost(&mut s, GraphKind::TerminalPrefill, 2, 128, 256, 2 * MS);
        set_packed_cost(&mut s, GraphKind::TerminalPrefill, 2, 256, 512, 3 * MS);

        let mut spec0 = super::tests::spec(200, 16);
        spec0.message_boundaries = vec![100, 200];
        let mut spec1 = super::tests::spec(200, 16);
        spec1.prompt = (1000..1200).collect();
        spec1.message_boundaries = vec![100, 200];
        let h0 = s.admit(spec0).unwrap();
        let h1 = s.admit(spec1).unwrap();
        initialize(&mut s, h0);
        initialize(&mut s, h1);
        assert_eq!(
            s.estimated_checkpoint_cut(s.request(h0).unwrap()),
            Some(100),
            "expected estimated_checkpoint_cut=100 before snapshot exhaustion"
        );
        assert_eq!(
            s.checkpoint_cut(s.request(h0).unwrap()),
            Some(100),
            "expected checkpoint_cut=100 before snapshot exhaustion"
        );

        let before = s.plan().unwrap();
        assert_eq!(before.kind, GraphKind::TerminalPrefill);
        assert_eq!(
            (before.batch_capacity, before.token_capacity, before.packed_token_capacity),
            (2, 128, 256)
        );
        assert!(before.lanes.iter().all(|l| l.tokens == 100));

        let mut held = Vec::new();
        while let Some(snapshot) = s.reserve_snapshot(0) {
            held.push(snapshot);
        }
        assert!(!held.is_empty());
        assert!(s.free_snapshots.is_empty());
        assert_eq!(s.estimated_checkpoint_cut(s.request(h0).unwrap()), Some(100));
        assert_eq!(s.checkpoint_cut(s.request(h0).unwrap()), Some(200));

        let after = s.plan().unwrap();
        assert_eq!(after.kind, GraphKind::TerminalPrefill);
        assert_eq!(
            (after.batch_capacity, after.token_capacity, after.packed_token_capacity),
            (2, 256, 512)
        );
        assert_eq!(after.lanes.len(), 2);
        assert!(after.lanes.iter().all(|l| l.tokens == 200));

        // Release snapshots and verify committing + completing the packed Message cut arms
        // disjoint captures and anchor guards on every lane with zero storage skips.
        for snapshot in held {
            s.release_snapshot(snapshot);
        }
        let packed_cut = s.plan().unwrap();
        assert_eq!(packed_cut.kind, GraphKind::TerminalPrefill);
        assert_eq!(
            (packed_cut.batch_capacity, packed_cut.token_capacity, packed_cut.packed_token_capacity),
            (2, 128, 256)
        );
        assert!(packed_cut.lanes.iter().all(|l| l.tokens == 100));

        let fence = Fence(s.submitted.0 + 1);
        s.commit(&packed_cut, fence).unwrap();
        assert_eq!(s.stats().checkpoint_skip_storage, 0);
        let c0 = s.request(h0).unwrap().checkpoint_capture.expect("h0 capture armed");
        let c1 = s.request(h1).unwrap().checkpoint_capture.expect("h1 capture armed");
        let g0 = s.request(h0).unwrap().anchor_guard.expect("h0 anchor guard reserved");
        let g1 = s.request(h1).unwrap().anchor_guard.expect("h1 anchor guard reserved");
        assert_eq!(c0.role, crate::cache::RetentionRole::Message);
        assert_eq!(c1.role, crate::cache::RetentionRole::Message);
        let reserved: std::collections::BTreeSet<_> = [c0.snapshot, c1.snapshot, g0, g1].into();
        assert_eq!(reserved.len(), 4, "all packed capture and guard snapshots must be disjoint");

        let mut recs = completion_records(&s, &packed_cut, fence, 42);
        for handle in [h0, h1] {
            recs[handle.slot as usize].generated_tokens = 0;
            recs[handle.slot as usize].token_id = -1;
        }
        s.complete(fence, &recs, gpu_time(2 * MS)).unwrap();
        assert_eq!(s.request(h0).unwrap().phase, RequestPhase::Snapshot);
        assert_eq!(s.request(h1).unwrap().phase, RequestPhase::Snapshot);
    }

    // Case B: When snapshot exhaustion expands each lane past what any packed shape's
    // aggregate P budget can hold, available_plan falls back to solo prefill instead of
    // keeping stale split lengths or exceeding P.
    {
        let packed_shapes = [(GraphKind::TerminalPrefill, 2, 256, 256)];
        let mut s = build_scheduler(&packed_shapes);
        set_packed_cost(&mut s, GraphKind::TerminalPrefill, 2, 256, 256, 2 * MS);

        let mut spec0 = super::tests::spec(200, 16);
        spec0.message_boundaries = vec![100, 200];
        let mut spec1 = super::tests::spec(200, 16);
        spec1.prompt = (2000..2200).collect();
        spec1.message_boundaries = vec![100, 200];
        let h0 = s.admit(spec0).unwrap();
        let h1 = s.admit(spec1).unwrap();
        initialize(&mut s, h0);
        initialize(&mut s, h1);
        assert_eq!(
            s.estimated_checkpoint_cut(s.request(h0).unwrap()),
            Some(100),
            "expected estimated_checkpoint_cut=100 before snapshot exhaustion"
        );
        assert_eq!(
            s.checkpoint_cut(s.request(h0).unwrap()),
            Some(100),
            "expected checkpoint_cut=100 before snapshot exhaustion"
        );

        let before = s.plan().unwrap();
        assert_eq!(before.kind, GraphKind::TerminalPrefill);
        assert_eq!(
            (before.batch_capacity, before.token_capacity, before.packed_token_capacity),
            (2, 256, 256)
        );
        assert!(before.lanes.iter().all(|l| l.tokens == 100));

        let mut held = Vec::new();
        while let Some(snapshot) = s.reserve_snapshot(0) {
            held.push(snapshot);
        }
        assert!(s.free_snapshots.is_empty());
        assert_eq!(s.estimated_checkpoint_cut(s.request(h0).unwrap()), Some(100));
        assert_eq!(s.checkpoint_cut(s.request(h0).unwrap()), Some(200));

        let after = s.plan().unwrap();
        assert_eq!(after.kind, GraphKind::TerminalPrefill);
        assert_eq!(after.batch_capacity, 1);
        assert_eq!(after.packed_token_capacity, 0);
        assert_eq!(after.lanes.len(), 1);
        assert_eq!(after.lanes[0].tokens, 200);
    }
}

#[test]
fn packed_prefill_multi_lane_checkpoint_captures_and_anchor_waiting() {
    let set_packed_cost =
        |s: &mut RequestScheduler, kind: GraphKind, batch: usize, width: usize, packed: usize, ns: u64| {
            let step = ScheduledStep {
                draft_tokens: 0,
                kind,
                batch_capacity: batch,
                token_capacity: width,
                packed_token_capacity: packed,
                mixed: None,
                lanes: vec![],
                requires_feedback: true,
            };
            s.costs.set_measured(&step, ns);
        };
    let build_scheduler_with_catalog = |pages: u32, snapshots: u32, extra_batch3: bool| {
        let mut s = super::tests::scheduler(4, pages, snapshots);
        let terminal_caps = [64usize, 128, 256, 512];
        s.prefill_graphs(&terminal_caps).unwrap();
        s.terminal_prefill_graphs(&terminal_caps).unwrap();
        let mut packed_shapes = vec![(GraphKind::TerminalPrefill, 2, 128, 256)];
        if extra_batch3 {
            packed_shapes.push((GraphKind::TerminalPrefill, 3, 128, 384));
        }
        s.packed_prefill_graphs(&packed_shapes).unwrap();
        let mut graphs = super::tests::duration_graphs(4);
        for cap in terminal_caps {
            graphs.push(crate::execution::GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
                name: format!("tp-1-{cap}"),
                kind: GraphKind::TerminalPrefill,
                sampling_mode: SamplingMode::General,
                handle: 1,
                batch_capacity: 1,
                token_capacity: cap,
                prefill_capacity: 0,
                packed_token_capacity: 0,
                draft_tokens: 0,
                confidence_width: 0,
                estimated_duration_ns: 20 * MS,
                input_bindings: vec![],
                tuned_bindings: vec![],
            });
        }
        graphs.push(crate::execution::GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
            name: "tp-2-128-256".into(),
            kind: GraphKind::TerminalPrefill,
            sampling_mode: SamplingMode::General,
            handle: 1,
            batch_capacity: 2,
            token_capacity: 128,
            prefill_capacity: 0,
            packed_token_capacity: 256,
            draft_tokens: 0,
            confidence_width: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
        });
        if extra_batch3 {
            graphs.push(crate::execution::GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
                name: "tp-3-128-384".into(),
                kind: GraphKind::TerminalPrefill,
                sampling_mode: SamplingMode::General,
                handle: 1,
                batch_capacity: 3,
                token_capacity: 128,
                prefill_capacity: 0,
                packed_token_capacity: 384,
                draft_tokens: 0,
                confidence_width: 0,
                estimated_duration_ns: 0,
                input_bindings: vec![],
                tuned_bindings: vec![],
            });
        }
        s.measured_graph_durations(&graphs).unwrap();
        throughput_only(&mut s);
        s.policy.checkpoint_extra_work_fraction = 0.5;
        set_cost(&mut s, GraphKind::Snapshot, 1, 1, MS / 10);
        set_cost(&mut s, GraphKind::Decode, 1, 1, MS);
        for cap in terminal_caps {
            let solo_ns = cap as u64 * 100_000;
            set_cost(&mut s, GraphKind::Prefill, 1, cap, solo_ns);
            set_cost(&mut s, GraphKind::TerminalPrefill, 1, cap, solo_ns);
        }
        set_packed_cost(&mut s, GraphKind::TerminalPrefill, 2, 128, 256, 2 * MS);
        if extra_batch3 {
            set_packed_cost(&mut s, GraphKind::TerminalPrefill, 3, 128, 384, 2 * MS);
        }
        s
    };
    let build_scheduler_with_pages =
        |pages: u32, snapshots: u32| build_scheduler_with_catalog(pages, snapshots, false);
    let build_scheduler = |snapshots: u32| build_scheduler_with_pages(512, snapshots);
    let publish_evictable = |s: &mut RequestScheduler, snap: SnapshotId, token: u32| {
        s.reserve_snapshot_id(snap);
        let mut history = PrefixHistory::new([9; 32]);
        history.append(&[token], &[]).unwrap();
        s.cache
            .publish(
                &history,
                &Publication {
                    parent: None,
                    consumed_tokens: 1,
                    tail_pages: Vec::new(),
                    snapshot: StateSnapshot {
                        id: snap,
                        consumed_tokens: 1,
                    },
                    ready_after: Fence(0),
                },
            )
            .unwrap()
            .id()
    };

    // Case 1: Multi-lane Endpoint captures (anchor=100 < prompt_tokens=200) arm disjoint
    // snapshots on both lanes with zero storage skips.
    {
        let mut s = build_scheduler(16);
        let mut spec0 = super::tests::spec(200, 16);
        spec0.message_boundaries = vec![100];
        let mut spec1 = super::tests::spec(200, 16);
        spec1.prompt = (3000..3200).collect();
        spec1.message_boundaries = vec![100];
        let h0 = s.admit(spec0).unwrap();
        let h1 = s.admit(spec1).unwrap();
        initialize(&mut s, h0);
        initialize(&mut s, h1);

        // Step 1 hits the Anchor cut at token 100 on both lanes.
        let anchor_step = s.plan().unwrap();
        assert_eq!(anchor_step.kind, GraphKind::TerminalPrefill);
        assert_eq!(anchor_step.batch_capacity, 2);
        assert!(anchor_step.lanes.iter().all(|l| l.tokens == 100));
        let f1 = Fence(s.submitted.0 + 1);
        s.commit(&anchor_step, f1).unwrap();
        assert_eq!(s.stats().checkpoint_skip_storage, 0);
        let mut recs = completion_records(&s, &anchor_step, f1, 11);
        for handle in [h0, h1] {
            recs[handle.slot as usize].generated_tokens = 0;
            recs[handle.slot as usize].token_id = -1;
        }
        s.complete(f1, &recs, gpu_time(2 * MS)).unwrap();
        for handle in [h0, h1] {
            assert_eq!(s.request(handle).unwrap().phase, RequestPhase::Snapshot);
        }
        // Drain Snapshot copies (batched or solo) so both lanes return to Prefill at position 100.
        while s.request(h0).unwrap().phase == RequestPhase::Snapshot
            || s.request(h1).unwrap().phase == RequestPhase::Snapshot
        {
            let snap_plan = s.plan().unwrap();
            assert_eq!(snap_plan.kind, GraphKind::Snapshot);
            let f = Fence(s.submitted.0 + 1);
            s.commit(&snap_plan, f).unwrap();
            let recs = completion_records(&s, &snap_plan, f, 12);
            s.complete(f, &recs, gpu_time(MS / 10)).unwrap();
        }
        assert_eq!(s.request(h0).unwrap().phase, RequestPhase::Prefill);
        assert_eq!(s.request(h1).unwrap().phase, RequestPhase::Prefill);

        // Step 2 finishes tokens 100..200 and hits the Endpoint cut on both lanes.
        let endpoint_step = s.plan().unwrap();
        assert_eq!(endpoint_step.kind, GraphKind::TerminalPrefill);
        assert_eq!(endpoint_step.batch_capacity, 2);
        assert!(endpoint_step.lanes.iter().all(|l| l.tokens == 100));
        let f2 = Fence(s.submitted.0 + 1);
        s.commit(&endpoint_step, f2).unwrap();
        assert_eq!(
            s.stats().checkpoint_skip_storage,
            0,
            "packed prefill lanes must reserve disjoint snapshots without storage skips"
        );
        let c0 = s.request(h0).unwrap().checkpoint_capture.expect("h0 endpoint capture armed");
        let c1 = s.request(h1).unwrap().checkpoint_capture.expect("h1 endpoint capture armed");
        assert_eq!(c0.role, crate::cache::RetentionRole::Endpoint);
        assert_eq!(c1.role, crate::cache::RetentionRole::Endpoint);
        assert_ne!(c0.snapshot, c1.snapshot);

        let recs = completion_records(&s, &endpoint_step, f2, 13);
        s.complete(f2, &recs, gpu_time(2 * MS)).unwrap();
        assert_eq!(s.request(h0).unwrap().phase, RequestPhase::Snapshot);
        assert_eq!(s.request(h1).unwrap().phase, RequestPhase::Snapshot);
    }

    // Case 2: Under 1 free snapshot across two Anchor lanes, plan_checkpoints quotes
    // cumulatively so checkpoint_anchor_waiting waits iff a 2nd snapshot is retiring.
    {
        let mut s = build_scheduler(2);
        let mut spec0 = super::tests::spec(100, 16);
        spec0.message_boundaries = vec![100];
        let mut spec1 = super::tests::spec(100, 16);
        spec1.prompt = (4000..4100).collect();
        spec1.message_boundaries = vec![100];
        let mut spec_dec = super::tests::spec(64, 16);
        spec_dec.prompt = (5000..5064).collect();
        let h0 = s.admit(spec0).unwrap();
        let h1 = s.admit(spec1).unwrap();
        let h_dec = s.admit(spec_dec).unwrap();
        initialize(&mut s, h0);
        initialize(&mut s, h1);
        initialize(&mut s, h_dec);
        // Move h_dec to Decode so we can hold an active in-flight submission.
        {
            let req = s.request_mut(h_dec).unwrap();
            req.phase = RequestPhase::Decode;
            req.consumed_tokens = 64;
            req.scheduled_consumed = 64;
            req.generated_tokens = 1;
        }

        // Build the packed Anchor step before placing a Decode submission in flight.
        let packed_step = s.plan().unwrap().step;
        assert_eq!(packed_step.kind, GraphKind::TerminalPrefill);
        assert_eq!(packed_step.lanes.len(), 2);

        // Hold one of the two snapshots so only 1 free snapshot remains.
        let held_snap = s.reserve_snapshot(0).unwrap();
        assert_eq!(s.free_snapshot_count(), 1);

        // Submit a Decode step on h_dec so `submissions` is non-empty.
        let decode_plan = s.phase_plan(GraphKind::Decode, Some(h_dec));
        let f_dec = Fence(s.submitted.0 + 1);
        s.commit(&decode_plan, f_dec).unwrap();

        // With only a retiring KV page (0 retiring snapshots), waiting cannot unlock a
        // 2nd snapshot for lane 1, so checkpoint_anchor_waiting must stay false.
        let held_page = s.free_pages.pop_first().unwrap();
        s.retired.push(RetiredRequest {
            image_slot: None,
            audio_slot: None,
            pages: vec![held_page],
            snapshots: [None; 5],
            slot: 3,
            through: f_dec,
        });
        let plans_page_only = s.plan_checkpoints(&packed_step);
        assert_eq!(plans_page_only.len(), 2);
        assert!(
            !s.checkpoint_anchor_waiting(&plans_page_only),
            "retiring only a KV page must not trigger anchor wait for a 2nd snapshot"
        );

        // Once the held snapshot is retiring at f_dec, checkpoint_anchor_waiting must wait
        // instead of double-counting the single free snapshot across both Anchor lanes.
        s.retired[0].snapshots[0] = Some(held_snap);
        let plans_waiting = s.plan_checkpoints(&packed_step);
        assert!(
            s.checkpoint_anchor_waiting(&plans_waiting),
            "2 Anchor lanes with 1 free + 1 retiring snapshot must wait for retirement"
        );

        // Completing the in-flight Decode retires `held_snap`; both Anchor lanes now quote
        // disjoint snapshots and commit with zero storage skips.
        let dec_recs = completion_records(&s, &decode_plan, f_dec, 99);
        s.complete(f_dec, &dec_recs, gpu_time(MS)).unwrap();
        assert_eq!(s.free_snapshot_count(), 2);
        let final_plan = s.plan().unwrap();
        assert_eq!(final_plan.kind, GraphKind::TerminalPrefill);
        assert_eq!(final_plan.lanes.len(), 2);
        let f_pack = Fence(s.submitted.0 + 1);
        s.commit(&final_plan, f_pack).unwrap();
        assert_eq!(s.stats().checkpoint_skip_storage, 0);
        let c0 = s.request(h0).unwrap().checkpoint_capture.expect("h0 anchor armed");
        let c1 = s.request(h1).unwrap().checkpoint_capture.expect("h1 anchor armed");
        assert_ne!(c0.snapshot, c1.snapshot);
    }

    // Case 3: External snapshot reservation between plan() and commit() still triggers
    // stale-quote rejection on lane 0 while rescuing its anchor guard.
    {
        let mut s = build_scheduler(16);
        let mut spec0 = super::tests::spec(200, 16);
        spec0.message_boundaries = vec![100, 200];
        let mut spec1 = super::tests::spec(200, 16);
        spec1.prompt = (6000..6200).collect();
        spec1.message_boundaries = vec![100, 200];
        let h0 = s.admit(spec0).unwrap();
        let h1 = s.admit(spec1).unwrap();
        initialize(&mut s, h0);
        initialize(&mut s, h1);

        let plan = s.plan().unwrap();
        assert_eq!(plan.kind, GraphKind::TerminalPrefill);
        assert_eq!(plan.lanes.len(), 2);
        let _external = s.reserve_snapshot(0).unwrap();
        let f = Fence(s.submitted.0 + 1);
        s.commit(&plan, f).unwrap();
        assert!(
            s.request(h0).unwrap().checkpoint_capture.is_none(),
            "stale Message quote on lane 0 must be rejected after external reservation"
        );
        assert!(s.request(h0).unwrap().anchor_guard.is_some());
        assert_eq!(s.stats().checkpoint_skip_storage, 1);
    }

    // Case 4: Multi-lane packed checkpoint quoting with non-empty `quote.victims` on lane 0
    // advances `SnapshotQuotePool::cache` so lane 1 evicts disjoint victims and commits cleanly.
    {
        let mut s = build_scheduler(4);
        for i in 0..4u32 {
            publish_evictable(&mut s, SnapshotId(i), 9000 + i);
        }
        assert_eq!(s.free_snapshot_count(), 0);

        let mut spec0 = super::tests::spec(200, 16);
        spec0.message_boundaries = vec![100, 200];
        let mut spec1 = super::tests::spec(200, 16);
        spec1.prompt = (7000..7200).collect();
        spec1.message_boundaries = vec![100, 200];
        let h0 = s.admit(spec0).unwrap();
        let h1 = s.admit(spec1).unwrap();
        initialize(&mut s, h0);
        initialize(&mut s, h1);

        let plan = s.plan().unwrap();
        assert_eq!(plan.kind, GraphKind::TerminalPrefill);
        assert_eq!(plan.batch_capacity, 2);
        assert!(plan.lanes.iter().all(|l| l.tokens == 100));

        let plans = s.plan_checkpoints(&plan.step);
        assert_eq!(plans.len(), 2);
        let q0 = plans[0].quote().expect("lane 0 must quote via eviction");
        let q1 = plans[1].quote().expect("lane 1 must quote via disjoint eviction");
        assert!(!q0.victims.is_empty());
        assert!(!q1.victims.is_empty());
        let v0: std::collections::BTreeSet<_> = q0.victims.iter().copied().collect();
        let v1: std::collections::BTreeSet<_> = q1.victims.iter().copied().collect();
        assert!(v0.is_disjoint(&v1), "packed lanes must evict disjoint checkpoint victims");
        let s0: std::collections::BTreeSet<_> = q0.snapshots.iter().copied().collect();
        let s1: std::collections::BTreeSet<_> = q1.snapshots.iter().copied().collect();
        assert!(s0.is_disjoint(&s1), "packed lanes must reserve disjoint evicted snapshots");

        let f = Fence(s.submitted.0 + 1);
        s.commit(&plan, f).unwrap();
        assert_eq!(s.stats().checkpoint_skip_storage, 0);
        assert_eq!(s.stats().snapshot_evictions, 4);
        let c0 = s.request(h0).unwrap().checkpoint_capture.expect("h0 capture armed");
        let c1 = s.request(h1).unwrap().checkpoint_capture.expect("h1 capture armed");
        let g0 = s.request(h0).unwrap().anchor_guard.expect("h0 anchor guard reserved");
        let g1 = s.request(h1).unwrap().anchor_guard.expect("h1 anchor guard reserved");
        let reserved: std::collections::BTreeSet<_> = [c0.snapshot, c1.snapshot, g0, g1].into();
        assert_eq!(reserved.len(), 4);
    }

    // Case 5: Multi-lane packed checkpoint quoting with `share_snapshot_pages(...)` aliased
    // backing under `decode_growth_pages` pressure tracks overlapping alias refcounts and
    // cumulative `available_pages` across both lanes.
    for (target_growth, expect_lane1_message) in [(4usize, true), (6usize, false)] {
        let mut s = build_scheduler_with_pages(26, 5);
        // Overlapping alias geometry on pages 14..26:
        // - S0 (14..18): held by evictable cp0; shares 16..18 with pinned S1 and free S4.
        // - S1 (16..20): held by pinned cp1; keeps refs[16..18] >= 1 even when cp0 evicts.
        // - S2 (20..24): free, costs 4 fresh backing pages.
        // - S3 (24..26): free, costs 2 fresh backing pages.
        // - S4 (16..18): free, costs 0 fresh backing pages (covered by pinned S1).
        s.share_snapshot_pages(&[14..18, 16..20, 20..24, 24..26, 16..18])
            .unwrap();

        let mut spec0 = super::tests::spec(200, 16);
        spec0.message_boundaries = vec![100, 200];
        let mut spec1 = super::tests::spec(200, 16);
        spec1.prompt = (8000..8200).collect();
        spec1.message_boundaries = vec![100, 200];
        let mut spec_dec = super::tests::spec(60, 512);
        spec_dec.prompt = (8500..8560).collect();
        spec_dec.growable_output = true;
        let h0 = s.admit(spec0).unwrap();
        let h1 = s.admit(spec1).unwrap();
        let h_dec = s.admit(spec_dec).unwrap();
        initialize(&mut s, h0);
        initialize(&mut s, h1);
        initialize(&mut s, h_dec);
        {
            let reserved = s.request(h_dec).unwrap().reserved_pages.len();
            let req = s.request_mut(h_dec).unwrap();
            req.phase = RequestPhase::Decode;
            let tokens = ((reserved + target_growth - 1) * 64) as u64;
            req.consumed_tokens = tokens;
            req.scheduled_consumed = tokens;
            req.generated_tokens = (tokens - 60) as u32;
        }
        assert_eq!(s.decode_growth_pages(), target_growth);

        let _cp0 = publish_evictable(&mut s, SnapshotId(0), 9200);
        let cp1 = publish_evictable(&mut s, SnapshotId(1), 9201);
        s.cache.pin(cp1).unwrap();
        // Pages 0..10 are held by h0/h1/h_dec and 14..20 by cp0/cp1, leaving 10 free pages.
        assert_eq!(s.free_page_count(), 10);

        let plan = s.plan().unwrap();
        assert_eq!(plan.kind, GraphKind::TerminalPrefill);
        assert_eq!(plan.batch_capacity, 2);
        assert!(plan.lanes.iter().all(|l| l.tokens == 100));

        let plans = s.plan_checkpoints(&plan.step);
        assert_eq!(plans.len(), 2);
        assert!(plans[0].quote().is_some());
        if expect_lane1_message {
            let q1 = plans[1]
                .quote()
                .expect("lane 1 must fit after evicting cp0 when growth pressure is 4");
            assert!(!q1.victims.is_empty());
        } else {
            assert!(
                plans[1].quote().is_none(),
                "lane 1 must see lane 0's aliased backing consumption and cp1's retained refs under growth pressure 6"
            );
        }

        let f = Fence(s.submitted.0 + 1);
        s.commit(&plan, f).unwrap();
        assert!(
            s.free_page_count() >= s.decode_growth_pages(),
            "committed packed quotes must preserve decode_growth_pages headroom"
        );
        if expect_lane1_message {
            assert_eq!(s.stats().checkpoint_skip_storage, 0);
            assert_eq!(s.stats().snapshot_evictions, 1);
            assert_eq!(s.free_page_count(), target_growth);
            let c0 = s.request(h0).unwrap().checkpoint_capture.expect("h0 capture armed");
            let c1 = s.request(h1).unwrap().checkpoint_capture.expect("h1 capture armed");
            let g0 = s.request(h0).unwrap().anchor_guard.expect("h0 guard reserved");
            let g1 = s.request(h1).unwrap().anchor_guard.expect("h1 guard reserved");
            let reserved: std::collections::BTreeSet<_> =
                [c0.snapshot, c1.snapshot, g0, g1].into();
            assert_eq!(reserved.len(), 4);
        } else {
            assert_eq!(s.stats().checkpoint_skip_storage, 1);
            assert!(s.request(h0).unwrap().checkpoint_capture.is_some());
            assert!(s.request(h1).unwrap().checkpoint_capture.is_none());
            assert!(s.request(h1).unwrap().anchor_guard.is_some());
        }
    }

    // Case 6: SnapshotQuotePool avoids cloning the pool on zero-eviction and
    // zero-evictable-victim paths, skips redundant Anchor re-quoting when
    // `rows == 1 && planned_rows == 1`, and preserves Anchor re-quoting when
    // `planned_rows > 1`.
    {
        // 6a: Zero-eviction multi-lane Anchor (`rows == 1, planned_rows == 1`) and
        // multi-cut Anchor (`rows == 1, planned_rows == 2`) both perform 0 pool clones.
        for (prompt_len, boundaries) in [(100usize, vec![100usize]), (200usize, vec![100usize])] {
            let mut s = build_scheduler(8);
            let mut spec0 = super::tests::spec(prompt_len, 16);
            spec0.message_boundaries = boundaries.clone();
            let mut spec1 = super::tests::spec(prompt_len, 16);
            spec1.prompt = (9000..9000 + prompt_len as u32).collect();
            spec1.message_boundaries = boundaries;
            let h0 = s.admit(spec0).unwrap();
            let h1 = s.admit(spec1).unwrap();
            initialize(&mut s, h0);
            initialize(&mut s, h1);

            let step = s.plan().unwrap().step;
            assert_eq!(step.lanes.len(), 2);
            cache_memory::SNAPSHOT_POOL_CLONES.set(0);
            let plans = s.plan_checkpoints(&step);
            assert_eq!(
                cache_memory::SNAPSHOT_POOL_CLONES.get(),
                0,
                "zero-eviction packed prefill quoting must not clone SnapshotQuotePool"
            );
            assert_eq!(plans.len(), 2);
            let q0 = plans[0].quote().expect("lane 0 quote");
            let q1 = plans[1].quote().expect("lane 1 quote");
            assert_ne!(q0.snapshots, q1.snapshots);
        }

        // 6b: Exhausted pool with zero evictable checkpoints across 2 Anchor lanes performs
        // 0 pool clones (lane 0 hits the immediate path; lane 1 exits before cloning).
        {
            let mut s = build_scheduler(2);
            let mut spec0 = super::tests::spec(100, 16);
            spec0.message_boundaries = vec![100];
            let mut spec1 = super::tests::spec(100, 16);
            spec1.prompt = (9400..9500).collect();
            spec1.message_boundaries = vec![100];
            let h0 = s.admit(spec0).unwrap();
            let h1 = s.admit(spec1).unwrap();
            initialize(&mut s, h0);
            initialize(&mut s, h1);
            let step = s.plan().unwrap().step;
            let _held = s.reserve_snapshot(0).unwrap();

            cache_memory::SNAPSHOT_POOL_CLONES.set(0);
            let plans = s.plan_checkpoints(&step);
            assert_eq!(
                cache_memory::SNAPSHOT_POOL_CLONES.get(),
                0,
                "un-evictable exhausted pool must not clone SnapshotQuotePool"
            );
            assert!(plans[0].quote().is_some());
            assert!(plans[1].quote().is_none());
        }

        // 6c: Eviction path on unguarded Anchor cuts with `rows == 1 && planned_rows == 1`
        // clones once per lane (reusing `quote` instead of re-quoting `pool.quote_snapshots`).
        {
            let mut s = build_scheduler(2);
            publish_evictable(&mut s, SnapshotId(0), 9600);
            publish_evictable(&mut s, SnapshotId(1), 9601);
            assert_eq!(s.free_snapshot_count(), 0);

            let mut spec0 = super::tests::spec(100, 16);
            spec0.message_boundaries = vec![100];
            let mut spec1 = super::tests::spec(100, 16);
            spec1.prompt = (9700..9800).collect();
            spec1.message_boundaries = vec![100];
            let h0 = s.admit(spec0).unwrap();
            let h1 = s.admit(spec1).unwrap();
            initialize(&mut s, h0);
            initialize(&mut s, h1);

            let plan = s.plan().unwrap();
            assert_eq!(plan.lanes.len(), 2);
            cache_memory::SNAPSHOT_POOL_CLONES.set(0);
            let plans = s.plan_checkpoints(&plan.step);
            assert_eq!(
                cache_memory::SNAPSHOT_POOL_CLONES.get(),
                2,
                "each Anchor lane with planned_rows == 1 must clone at most once under eviction"
            );
            let q0 = plans[0].quote().expect("lane 0 evicted quote");
            let q1 = plans[1].quote().expect("lane 1 evicted quote");
            assert_ne!(q0.victims, q1.victims);
            assert_ne!(q0.snapshots, q1.snapshots);

            let f = Fence(s.submitted.0 + 1);
            s.commit(&plan, f).unwrap();
            assert_eq!(s.stats().checkpoint_skip_storage, 0);
            assert_eq!(s.stats().snapshot_evictions, 2);
            let c0 = s.request(h0).unwrap().checkpoint_capture.expect("h0 anchor armed");
            let c1 = s.request(h1).unwrap().checkpoint_capture.expect("h1 anchor armed");
            assert_ne!(c0.snapshot, c1.snapshot);
        }

        // 6d: Unguarded Anchor with `planned_rows == 2` still advances the pool via
        // `pool.quote_snapshots(1, 0, rank)` when `quote` (`planned_rows == 2`) returns None.
        {
            let mut s = build_scheduler_with_catalog(512, 2, true);
            assert_eq!(s.free_snapshot_count(), 2);

            let mut spec0 = super::tests::spec(200, 16);
            spec0.message_boundaries = vec![100];
            let mut spec1 = super::tests::spec(200, 16);
            spec1.prompt = (9900..10100).collect();
            spec1.message_boundaries = vec![100];
            let mut spec2 = super::tests::spec(200, 16);
            spec2.prompt = (10200..10400).collect();
            spec2.message_boundaries = vec![100];
            let h0 = s.admit(spec0).unwrap();
            let h1 = s.admit(spec1).unwrap();
            let h2 = s.admit(spec2).unwrap();
            initialize(&mut s, h0);
            initialize(&mut s, h1);
            initialize(&mut s, h2);

            let plan = s.plan().unwrap();
            assert_eq!(plan.lanes.len(), 3);
            cache_memory::SNAPSHOT_POOL_CLONES.set(0);
            let plans = s.plan_checkpoints(&plan.step);
            assert_eq!(
                cache_memory::SNAPSHOT_POOL_CLONES.get(),
                0,
                "planned_rows == 2 failure with zero evictable checkpoints and Anchor 1-row immediate hit must not clone"
            );
            // Lane 0 quotes both planned rows (2 -> 1 free). Lane 1 fails `planned_rows == 2`
            // (`quote == None`) but its Anchor re-quote reserves the remaining free snapshot
            // (1 -> 0 free), so lane 2 observes `wait_snapshots == 3`.
            assert!(plans[0].quote().is_some());
            assert!(plans[1].quote().is_none());
            assert!(plans[2].quote().is_none());
            assert_eq!(plans[0].wait_snapshots(), 1);
            assert_eq!(plans[1].wait_snapshots(), 2);
            assert_eq!(plans[2].wait_snapshots(), 3);
            let f = Fence(s.submitted.0 + 1);
            s.commit(&plan, f).unwrap();
            assert_eq!(s.stats().checkpoint_skip_storage, 1);
            assert!(s.request(h0).unwrap().checkpoint_capture.is_some());
            assert!(s.request(h1).unwrap().checkpoint_capture.is_some());
            assert!(s.request(h2).unwrap().checkpoint_capture.is_none());
        }
    }
}

#[test]
fn gb10_short_warmup_extrapolates_upward_and_avoids_monolithic_prefill_stall() {
    use crate::execution::GraphDescriptor;

    // Modeled after HF#676 (2x DGX Spark GB10 TP2, prefill_chunk=4096):
    // Only Decode and Prefill(256) have been measured from short prompts.
    let caps = [128usize, 256, 512, 1024, 2048, 4096];
    let term_caps = [256usize, 512, 1024, 2048, 4096];
    let prefill_ns = |cap: usize| -> u64 {
        let ms = match cap {
            128 => 95,
            256 => 145,
            512 => 245,
            1024 => 440,
            2048 => 820,
            4096 => 1430,
            _ => 1430,
        };
        ms * MS
    };
    let terminal_ns = |cap: usize| prefill_ns(cap) + 15 * MS;
    let decode_ns = |batch: usize| -> u64 {
        let ms = match batch {
            1 => 45,
            2 => 52,
            4 => 65,
            _ => 65,
        };
        ms * MS
    };

    let mut s = RequestScheduler::new(
        [1; 32],
        SchedulerLimits {
            max_active: 8,
            request_slots: 8,
            max_sequence_tokens: 65_536,
            prefill_chunk_size: 4096,
            pages: 8192,
            snapshots: 128,
        },
        SchedulerCapabilities {
            completion_token_capacity: 1,
            vocabulary: 1024,
            page_tokens: 128,
            vision: crate::model::VisionCapabilities::disabled(),
            extra_features_per_image: 0,
            draft_pages_per_request: 0,
            completion_inputs: vec![],
            async_grammar_graphs: vec![],
            speculative_allocations: vec![],
            state_rows_per_request: None,
            core_parameters: vec![],
        },
    )
    .unwrap();
    s.prefill_graphs(&caps).unwrap();
    s.terminal_prefill_graphs(&term_caps).unwrap();
    let mut graphs = vec![
        GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
            name: "init-8".into(), kind: GraphKind::Init, sampling_mode: SamplingMode::General,
            confidence_width: 0, draft_tokens: 0, handle: 1, batch_capacity: 8, token_capacity: 1,
            packed_token_capacity: 0, prefill_capacity: 0, estimated_duration_ns: 0,
            input_bindings: vec![], tuned_bindings: vec![],
        },
        GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
            name: "snap-8".into(), kind: GraphKind::Snapshot, sampling_mode: SamplingMode::General,
            confidence_width: 0, draft_tokens: 0, handle: 2, batch_capacity: 8, token_capacity: 1,
            packed_token_capacity: 0, prefill_capacity: 0, estimated_duration_ns: 0,
            input_bindings: vec![], tuned_bindings: vec![],
        },
    ];
    for &b in &[1usize, 2, 4] {
        graphs.push(GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
            name: format!("decode-{b}"), kind: GraphKind::Decode, sampling_mode: SamplingMode::General,
            confidence_width: 0, draft_tokens: 0, handle: 10 + b, batch_capacity: b, token_capacity: 1,
            packed_token_capacity: 0, prefill_capacity: 0, estimated_duration_ns: 0,
            input_bindings: vec![], tuned_bindings: vec![],
        });
    }
    for &c in &caps {
        graphs.push(GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
            name: format!("prefill-{c}"), kind: GraphKind::Prefill, sampling_mode: SamplingMode::General,
            confidence_width: 0, draft_tokens: 0, handle: 100 + c, batch_capacity: 1, token_capacity: c,
            packed_token_capacity: 0, prefill_capacity: 0, estimated_duration_ns: 0,
            input_bindings: vec![], tuned_bindings: vec![],
        });
    }
    for &c in &term_caps {
        graphs.push(GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
            name: format!("terminal-prefill-{c}"), kind: GraphKind::TerminalPrefill, sampling_mode: SamplingMode::General,
            confidence_width: 0, draft_tokens: 0, handle: 1000 + c, batch_capacity: 1, token_capacity: c,
            packed_token_capacity: 0, prefill_capacity: 0, estimated_duration_ns: 0,
            input_bindings: vec![], tuned_bindings: vec![],
        });
    }
    s.graph_durations(&graphs).unwrap();
    set_cost(&mut s, GraphKind::Init, 8, 1, MS);
    set_cost(&mut s, GraphKind::Snapshot, 8, 1, 2 * MS);
    for &b in &[1usize, 2, 4] {
        set_cost(&mut s, GraphKind::Decode, b, 1, decode_ns(b));
    }
    // Only Prefill(256) was measured from earlier short prompts; 512..=4096 are all unmeasured!
    set_cost(&mut s, GraphKind::Prefill, 1, 256, prefill_ns(256));

    let d0 = add(&mut s, 1, 256, 80);
    let d1 = add(&mut s, 2, 256, 80);
    let decoders = [d0, d1];
    ready(&mut s, &decoders);
    let now = s.now_ns;
    for &h in &decoders {
        s.request_mut(h).unwrap().accounting.last_output_ns = Some(now);
    }
    let p_short = add(&mut s, 10, 4096, 8);
    let p_long = add(&mut s, 11, 16_384, 8);
    initialize(&mut s, p_short);
    initialize(&mut s, p_long);

    let mut active_decode_prefill_caps = Vec::new();
    let mut solo_prefill_caps = Vec::new();
    let mut max_decode_gap_ns = 0u64;
    let mut last_decode_ns = [s.now_ns; 2];

    for _ in 0..400 {
        let Some(plan) = s.plan() else { break };
        let decoders_active = decoders.iter().any(|&h| s.request(h).is_ok_and(|r| r.phase == RequestPhase::Decode));
        if plan.kind.is_prefill() {
            if decoders_active {
                active_decode_prefill_caps.push((plan.kind, plan.token_capacity));
            } else {
                solo_prefill_caps.push((plan.kind, plan.token_capacity));
            }
        }
        let dur_ns = match plan.kind {
            GraphKind::Prefill => prefill_ns(plan.token_capacity),
            GraphKind::TerminalPrefill => terminal_ns(plan.token_capacity),
            GraphKind::Decode => decode_ns(plan.batch_capacity),
            GraphKind::Snapshot => 2 * MS,
            _ => MS,
        };
        let fence = Fence(s.submitted.0 + 1);
        s.commit(&plan, fence).unwrap();
        s.advance_to(s.now_ns + dur_ns).unwrap();
        let emitted = if plan.kind.is_prefill() {
            let lane = &plan.lanes[0];
            let req = s.request(lane.request).unwrap();
            usize::from(lane.start_position + lane.tokens as u64 == req.prompt_tokens as u64)
        } else if plan.kind == GraphKind::Decode {
            1
        } else {
            0
        };
        complete_timed(&mut s, &plan, fence, emitted, true, gpu_time(dur_ns));
        if plan.kind == GraphKind::Decode {
            for lane in &plan.lanes {
                if let Some(pos) = decoders.iter().position(|&h| h == lane.request) {
                    max_decode_gap_ns = max_decode_gap_ns.max(s.now_ns - last_decode_ns[pos]);
                    last_decode_ns[pos] = s.now_ns;
                }
            }
        }
        // Stop once p_long completes prefill after decoders drain.
        if !decoders_active && !s.request(p_long).is_ok_and(|r| r.phase == RequestPhase::Prefill) {
            break;
        }
    }

    assert!(!active_decode_prefill_caps.is_empty(), "expected overlapped prefill steps");
    assert!(
        active_decode_prefill_caps.iter().all(|&(_, cap)| cap <= 1024),
        "upward extrapolation must prevent >1024-token prefill stalls while decoders are active: {active_decode_prefill_caps:?}"
    );
    assert!(
        max_decode_gap_ns < 700 * MS,
        "max decode ITL must stay well below 1.4s (got {} ms); active_prefills={active_decode_prefill_caps:?}",
        max_decode_gap_ns / MS
    );
    assert!(
        solo_prefill_caps.iter().any(|&(_, cap)| cap == 4096),
        "once decoders finish, solo prefill must immediately recover full 4096 capacity: {solo_prefill_caps:?}"
    );
}

#[test]
fn gb10_cold_start_with_active_decoders_seeds_smallest_prefill_then_extrapolates() {
    use crate::execution::GraphDescriptor;

    let caps = [128usize, 256, 512, 1024, 2048, 4096];
    let term_caps = [256usize, 512, 1024, 2048, 4096];
    let prefill_ns = |cap: usize| -> u64 {
        match cap {
            128 => 95 * MS,
            256 => 145 * MS,
            512 => 245 * MS,
            1024 => 440 * MS,
            2048 => 820 * MS,
            _ => 1430 * MS,
        }
    };
    let build = |policy: PolicyConfig| {
        let mut s = RequestScheduler::new(
            [1; 32],
            SchedulerLimits {
                max_active: 8,
                request_slots: 8,
                max_sequence_tokens: 65_536,
                prefill_chunk_size: 4096,
                pages: 8192,
                snapshots: 128,
            },
            SchedulerCapabilities {
                completion_token_capacity: 1,
                vocabulary: 1024,
                page_tokens: 128,
                vision: crate::model::VisionCapabilities::disabled(),
                extra_features_per_image: 0,
                draft_pages_per_request: 0,
                completion_inputs: vec![],
                async_grammar_graphs: vec![],
                speculative_allocations: vec![],
                state_rows_per_request: None,
                core_parameters: vec![],
            },
        )
        .unwrap();
        s.configure_policy(policy).unwrap();
        s.prefill_graphs(&caps).unwrap();
        s.terminal_prefill_graphs(&term_caps).unwrap();
        let mut graphs = vec![
            GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
                name: "init-8".into(), kind: GraphKind::Init, sampling_mode: SamplingMode::General,
                confidence_width: 0, draft_tokens: 0, handle: 1, batch_capacity: 8, token_capacity: 1,
                packed_token_capacity: 0, prefill_capacity: 0, estimated_duration_ns: 0,
                input_bindings: vec![], tuned_bindings: vec![],
            },
            GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
                name: "snap-8".into(), kind: GraphKind::Snapshot, sampling_mode: SamplingMode::General,
                confidence_width: 0, draft_tokens: 0, handle: 2, batch_capacity: 8, token_capacity: 1,
                packed_token_capacity: 0, prefill_capacity: 0, estimated_duration_ns: 0,
                input_bindings: vec![], tuned_bindings: vec![],
            },
            GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
                name: "decode-2".into(), kind: GraphKind::Decode, sampling_mode: SamplingMode::General,
                confidence_width: 0, draft_tokens: 0, handle: 12, batch_capacity: 2, token_capacity: 1,
                packed_token_capacity: 0, prefill_capacity: 0, estimated_duration_ns: 0,
                input_bindings: vec![], tuned_bindings: vec![],
            },
        ];
        for &c in &caps {
            graphs.push(GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
                name: format!("prefill-{c}"), kind: GraphKind::Prefill, sampling_mode: SamplingMode::General,
                confidence_width: 0, draft_tokens: 0, handle: 100 + c, batch_capacity: 1, token_capacity: c,
                packed_token_capacity: 0, prefill_capacity: 0, estimated_duration_ns: 0,
                input_bindings: vec![], tuned_bindings: vec![],
            });
        }
        for &c in &term_caps {
            graphs.push(GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
                name: format!("terminal-prefill-{c}"), kind: GraphKind::TerminalPrefill, sampling_mode: SamplingMode::General,
                confidence_width: 0, draft_tokens: 0, handle: 1000 + c, batch_capacity: 1, token_capacity: c,
                packed_token_capacity: 0, prefill_capacity: 0, estimated_duration_ns: 0,
                input_bindings: vec![], tuned_bindings: vec![],
            });
        }
        s.graph_durations(&graphs).unwrap();
        set_cost(&mut s, GraphKind::Init, 8, 1, MS);
    set_cost(&mut s, GraphKind::Snapshot, 8, 1, 2 * MS);
        set_cost(&mut s, GraphKind::Decode, 2, 1, 52 * MS);
        s
    };

    // 1. Balanced policy with 2 active decoders and ZERO measured prefill graphs:
    // Both a 4096-token prompt (eligible for TerminalPrefill(4096)) and a 16384-token prompt arrive.
    // First prefill discovery step must seed Prefill(128) (NOT Prefill(4096) or TerminalPrefill(4096))!
    let mut balanced = build(PolicyConfig::default());
    let d0 = add(&mut balanced, 1, 256, 64);
    let d1 = add(&mut balanced, 2, 256, 64);
    let now = balanced.now_ns;
    for h in [d0, d1] {
        let r = balanced.request_mut(h).unwrap();
        r.phase = RequestPhase::Decode;
        r.consumed_tokens = 256;
        r.scheduled_consumed = 256;
        r.generated_tokens = 1;
        r.accounting.last_output_ns = Some(now);
    }
    let p4k = add(&mut balanced, 10, 4096, 16);
    let p16k = add(&mut balanced, 11, 16_384, 16);
    initialize(&mut balanced, p4k);
    initialize(&mut balanced, p16k);

    let first = balanced.plan().unwrap();
    assert_eq!(first.kind, GraphKind::Prefill);
    assert_eq!(first.token_capacity, 128, "cold start under active decoders must seed smallest Prefill(128)");
    assert_eq!(first.origin, PlanOrigin::Discovery);

    // Complete Prefill(128) at 95ms -> next prefill step must extrapolate upward and avoid 2048/4096!
    let f1 = Fence(balanced.submitted.0 + 1);
    balanced.commit(&first, f1).unwrap();
    balanced.advance_to(balanced.now_ns + prefill_ns(128)).unwrap();
    complete_timed(&mut balanced, &first, f1, 0, false, gpu_time(prefill_ns(128)));

    let mut next_prefill = None;
    for _ in 0..40 {
        let plan = balanced.plan().unwrap();
        if plan.kind.is_prefill() {
            next_prefill = Some((plan.kind, plan.token_capacity));
            break;
        }
        let dur = if plan.kind == GraphKind::Decode { 52 * MS } else { MS };
        let f = Fence(balanced.submitted.0 + 1);
        balanced.commit(&plan, f).unwrap();
        balanced.advance_to(balanced.now_ns + dur).unwrap();
        complete_timed(&mut balanced, &plan, f, usize::from(plan.kind == GraphKind::Decode), true, gpu_time(dur));
    }
    let (_, next_cap) = next_prefill.expect("expected subsequent extrapolated prefill step");
    assert!(next_cap <= 1024, "post-seed extrapolated prefill must avoid monolithic 2048/4096 stall (got {next_cap})");

    // 2. Throughput policy (decode_age_price == 0.0) still discovers nat_fit (4096) directly.
    let mut throughput = build(PolicyConfig::throughput());
    let td0 = add(&mut throughput, 1, 256, 64);
    let td1 = add(&mut throughput, 2, 256, 64);
    ready(&mut throughput, &[td0, td1]);
    let tp16k = add(&mut throughput, 11, 16_384, 16);
    initialize(&mut throughput, tp16k);
    let tp_plan = throughput.plan().unwrap();
    assert_eq!(tp_plan.kind, GraphKind::Prefill);
    assert_eq!(tp_plan.token_capacity, 4096, "throughput policy must keep direct nat_fit discovery");

    // 3. Solo prompt under balanced (no active decoders) still discovers nat_fit (4096) directly.
    let mut solo = build(PolicyConfig::default());
    let sp16k = add(&mut solo, 11, 16_384, 16);
    initialize(&mut solo, sp16k);
    let solo_plan = solo.plan().unwrap();
    assert_eq!(solo_plan.kind, GraphKind::Prefill);
    assert_eq!(solo_plan.token_capacity, 4096, "solo balanced prefill must keep direct nat_fit discovery");
}

#[test]
fn cold_start_seed_respects_atomic_span_terminal_only_deferred_prefill_and_resume_only() {
    use crate::execution::GraphDescriptor;

    let caps = [128usize, 256, 512, 1024, 4096];
    let term_caps = [256usize, 512, 1024, 4096];
    let build = |with_decode: bool| {
        let mut s = RequestScheduler::new(
            [1; 32],
            SchedulerLimits {
                max_active: 8,
                request_slots: 8,
                max_sequence_tokens: 16_384,
                prefill_chunk_size: 4096,
                pages: 4096,
                snapshots: 64,
            },
            SchedulerCapabilities {
                completion_token_capacity: 1,
                vocabulary: 1024,
                page_tokens: 128,
                vision: crate::model::VisionCapabilities::disabled(),
                extra_features_per_image: 0,
                draft_pages_per_request: 0,
                completion_inputs: vec![],
                async_grammar_graphs: vec![],
                speculative_allocations: vec![],
                state_rows_per_request: None,
                core_parameters: vec![],
            },
        )
        .unwrap();
        s.prefill_graphs(&caps).unwrap();
        s.terminal_prefill_graphs(&term_caps).unwrap();
        let mut graphs = vec![
            GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
                name: "init-8".into(), kind: GraphKind::Init, sampling_mode: SamplingMode::General,
                confidence_width: 0, draft_tokens: 0, handle: 1, batch_capacity: 8, token_capacity: 1,
                packed_token_capacity: 0, prefill_capacity: 0, estimated_duration_ns: 0,
                input_bindings: vec![], tuned_bindings: vec![],
            },
            GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
                name: "snap-8".into(), kind: GraphKind::Snapshot, sampling_mode: SamplingMode::General,
                confidence_width: 0, draft_tokens: 0, handle: 2, batch_capacity: 8, token_capacity: 1,
                packed_token_capacity: 0, prefill_capacity: 0, estimated_duration_ns: 0,
                input_bindings: vec![], tuned_bindings: vec![],
            },
            GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
                name: "decode-1".into(), kind: GraphKind::Decode, sampling_mode: SamplingMode::General,
                confidence_width: 0, draft_tokens: 0, handle: 11, batch_capacity: 1, token_capacity: 1,
                packed_token_capacity: 0, prefill_capacity: 0, estimated_duration_ns: 0,
                input_bindings: vec![], tuned_bindings: vec![],
            },
            GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
                name: "resume-1".into(), kind: GraphKind::Resume, sampling_mode: SamplingMode::General,
                confidence_width: 0, draft_tokens: 0, handle: 12, batch_capacity: 1, token_capacity: 1,
                packed_token_capacity: 0, prefill_capacity: 0, estimated_duration_ns: 0,
                input_bindings: vec![], tuned_bindings: vec![],
            },
        ];
        for &c in &caps {
            graphs.push(GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
                name: format!("prefill-{c}"), kind: GraphKind::Prefill, sampling_mode: SamplingMode::General,
                confidence_width: 0, draft_tokens: 0, handle: 100 + c, batch_capacity: 1, token_capacity: c,
                packed_token_capacity: 0, prefill_capacity: 0, estimated_duration_ns: 0,
                input_bindings: vec![], tuned_bindings: vec![],
            });
        }
        for &c in &term_caps {
            graphs.push(GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
                name: format!("terminal-prefill-{c}"), kind: GraphKind::TerminalPrefill, sampling_mode: SamplingMode::General,
                confidence_width: 0, draft_tokens: 0, handle: 1000 + c, batch_capacity: 1, token_capacity: c,
                packed_token_capacity: 0, prefill_capacity: 0, estimated_duration_ns: 0,
                input_bindings: vec![], tuned_bindings: vec![],
            });
        }
        s.graph_durations(&graphs).unwrap();
        set_cost(&mut s, GraphKind::Init, 8, 1, MS);
    set_cost(&mut s, GraphKind::Snapshot, 8, 1, 2 * MS);
        set_cost(&mut s, GraphKind::Resume, 1, 1, 500_000);
        if with_decode {
            set_cost(&mut s, GraphKind::Decode, 1, 1, 40 * MS);
        }
        s
    };

    // 1. Atomic span [0, 300) requires capacity >= 512 (work == 0 for 128 and 256).
    let mut s_span = build(true);
    let dec = add(&mut s_span, 1, 256, 64);
    ready(&mut s_span, &[dec]);
    let p_span = add(&mut s_span, 2, 4096, 16);
    s_span.set_prefill_spans(p_span, &[0..300]).unwrap();
    initialize(&mut s_span, p_span);
    let plan_span = s_span.plan().unwrap();
    assert_eq!(plan_span.kind, GraphKind::Prefill);
    assert_eq!(plan_span.token_capacity, 512, "seed must skip capacities blocked by atomic span");

    // 2. Short 200-token prompt where every capacity >= 256 is terminal (terminal_only == true)
    // seeds TerminalPrefill(256).
    let mut s_term = RequestScheduler::new(
        [1; 32],
        SchedulerLimits {
            max_active: 8, request_slots: 8, max_sequence_tokens: 16_384,
            prefill_chunk_size: 4096, pages: 4096, snapshots: 64,
        },
        SchedulerCapabilities {
            completion_token_capacity: 1, vocabulary: 1024, page_tokens: 128,
            extra_features_per_image: 0,
            vision: crate::model::VisionCapabilities::disabled(), draft_pages_per_request: 0,
            completion_inputs: vec![],
            async_grammar_graphs: vec![], speculative_allocations: vec![],
            state_rows_per_request: None, core_parameters: vec![],
        },
    )
    .unwrap();
    s_term.prefill_graphs(&term_caps).unwrap();
    s_term.terminal_prefill_graphs(&term_caps).unwrap();
    let mut term_graphs = vec![
        GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
            name: "init-8".into(), kind: GraphKind::Init, sampling_mode: SamplingMode::General,
            confidence_width: 0, draft_tokens: 0, handle: 1, batch_capacity: 8, token_capacity: 1,
            packed_token_capacity: 0, prefill_capacity: 0, estimated_duration_ns: 0,
            input_bindings: vec![], tuned_bindings: vec![],
        },
        GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
            name: "snap-8".into(), kind: GraphKind::Snapshot, sampling_mode: SamplingMode::General,
            confidence_width: 0, draft_tokens: 0, handle: 2, batch_capacity: 8, token_capacity: 1,
            packed_token_capacity: 0, prefill_capacity: 0, estimated_duration_ns: 0,
            input_bindings: vec![], tuned_bindings: vec![],
        },
        GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
            name: "decode-1".into(), kind: GraphKind::Decode, sampling_mode: SamplingMode::General,
            confidence_width: 0, draft_tokens: 0, handle: 11, batch_capacity: 1, token_capacity: 1,
            packed_token_capacity: 0, prefill_capacity: 0, estimated_duration_ns: 0,
            input_bindings: vec![], tuned_bindings: vec![],
        },
    ];
    for &c in &term_caps {
        term_graphs.push(GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
            name: format!("prefill-{c}"), kind: GraphKind::Prefill, sampling_mode: SamplingMode::General,
            confidence_width: 0, draft_tokens: 0, handle: 100 + c, batch_capacity: 1, token_capacity: c,
            packed_token_capacity: 0, prefill_capacity: 0, estimated_duration_ns: 0,
            input_bindings: vec![], tuned_bindings: vec![],
        });
        term_graphs.push(GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
            name: format!("terminal-prefill-{c}"), kind: GraphKind::TerminalPrefill, sampling_mode: SamplingMode::General,
            confidence_width: 0, draft_tokens: 0, handle: 1000 + c, batch_capacity: 1, token_capacity: c,
            packed_token_capacity: 0, prefill_capacity: 0, estimated_duration_ns: 0,
            input_bindings: vec![], tuned_bindings: vec![],
        });
    }
    s_term.graph_durations(&term_graphs).unwrap();
    set_cost(&mut s_term, GraphKind::Init, 8, 1, MS);
    set_cost(&mut s_term, GraphKind::Snapshot, 8, 1, 2 * MS);
    set_cost(&mut s_term, GraphKind::Decode, 1, 1, 40 * MS);
    let dec = add(&mut s_term, 1, 256, 64);
    ready(&mut s_term, &[dec]);
    let p_short = add(&mut s_term, 2, 200, 16);
    initialize(&mut s_term, p_short);
    let plan_term = s_term.plan().unwrap();
    assert_eq!(plan_term.kind, GraphKind::TerminalPrefill);
    assert_eq!(plan_term.token_capacity, 256);

    // 3. Deferred prefill restricts seed to TERMINAL_PREFILL capacities (skips non-terminal-catalog
    // Prefill(128) and selects the smallest TERMINAL_PREFILL capacity 256 as non-terminal Prefill).
    let mut s_def = build(true);
    let dec = add(&mut s_def, 1, 256, 64);
    ready(&mut s_def, &[dec]);
    let p_def = add(&mut s_def, 2, 4096, 16);
    initialize(&mut s_def, p_def);
    s_def.request_mut(p_def).unwrap().deferred_prefill = true;
    let plan_def = s_def.plan().unwrap();
    assert_eq!(plan_def.kind, GraphKind::Prefill);
    assert_eq!(plan_def.token_capacity, 256);

    // 4. Resume-only (no measured Decode/Speculative) falls back to nat_fit (4096) since no decode floor exists.
    let mut s_res = build(false);
    let dec = add(&mut s_res, 1, 256, 64);
    ready(&mut s_res, &[dec]);
    let p_res = add(&mut s_res, 2, 8192, 16);
    initialize(&mut s_res, p_res);
    let plan_res = s_res.plan().unwrap();
    assert_eq!(plan_res.kind, GraphKind::Prefill);
    assert_eq!(plan_res.token_capacity, 4096);
}

#[test]
fn fast_gpu_upward_extrapolation_still_discovers_large_prefill_immediately() {
    use crate::execution::GraphDescriptor;

    // Fast SM120-like timings: Decode=20ms, Prefill(256)=24ms -> upward secant for 4096 is 84ms.
    // Even with 2 active decoders, 4096 tokens in 84ms beats 256 tokens in 24ms by ValueRate.
    let caps = [256usize, 512, 1024, 2048, 4096];
    let mut s = RequestScheduler::new(
        [1; 32],
        SchedulerLimits {
            max_active: 8,
            request_slots: 8,
            max_sequence_tokens: 16_384,
            prefill_chunk_size: 4096,
            pages: 4096,
            snapshots: 64,
        },
        SchedulerCapabilities {
            completion_token_capacity: 1,
            vocabulary: 1024,
            page_tokens: 128,
            vision: crate::model::VisionCapabilities::disabled(),
            extra_features_per_image: 0,
            draft_pages_per_request: 0,
            completion_inputs: vec![],
            async_grammar_graphs: vec![],
            speculative_allocations: vec![],
            state_rows_per_request: None,
            core_parameters: vec![],
        },
    )
    .unwrap();
    s.prefill_graphs(&caps).unwrap();
    let mut graphs = vec![
        GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
            name: "init-8".into(), kind: GraphKind::Init, sampling_mode: SamplingMode::General,
            confidence_width: 0, draft_tokens: 0, handle: 1, batch_capacity: 8, token_capacity: 1,
            packed_token_capacity: 0, prefill_capacity: 0, estimated_duration_ns: 0,
            input_bindings: vec![], tuned_bindings: vec![],
        },
        GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
            name: "snap-8".into(), kind: GraphKind::Snapshot, sampling_mode: SamplingMode::General,
            confidence_width: 0, draft_tokens: 0, handle: 2, batch_capacity: 8, token_capacity: 1,
            packed_token_capacity: 0, prefill_capacity: 0, estimated_duration_ns: 0,
            input_bindings: vec![], tuned_bindings: vec![],
        },
        GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
            name: "decode-2".into(), kind: GraphKind::Decode, sampling_mode: SamplingMode::General,
            confidence_width: 0, draft_tokens: 0, handle: 12, batch_capacity: 2, token_capacity: 1,
            packed_token_capacity: 0, prefill_capacity: 0, estimated_duration_ns: 0,
            input_bindings: vec![], tuned_bindings: vec![],
        },
    ];
    for &c in &caps {
        graphs.push(GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
            name: format!("prefill-{c}"), kind: GraphKind::Prefill, sampling_mode: SamplingMode::General,
            confidence_width: 0, draft_tokens: 0, handle: 100 + c, batch_capacity: 1, token_capacity: c,
            packed_token_capacity: 0, prefill_capacity: 0, estimated_duration_ns: 0,
            input_bindings: vec![], tuned_bindings: vec![],
        });
    }
    s.graph_durations(&graphs).unwrap();
    set_cost(&mut s, GraphKind::Init, 8, 1, MS);
    set_cost(&mut s, GraphKind::Snapshot, 8, 1, 2 * MS);
    set_cost(&mut s, GraphKind::Decode, 2, 1, 20 * MS);
    set_cost(&mut s, GraphKind::Prefill, 1, 256, 24 * MS);

    let d0 = add(&mut s, 1, 256, 64);
    let d1 = add(&mut s, 2, 256, 64);
    ready(&mut s, &[d0, d1]);
    let now = s.now_ns;
    for h in [d0, d1] {
        s.request_mut(h).unwrap().accounting.last_output_ns = Some(now);
    }
    let p8k = add(&mut s, 10, 8192, 16);
    initialize(&mut s, p8k);

    let mut chosen_prefill = None;
    for _ in 0..20 {
        let plan = s.plan().unwrap();
        if plan.kind == GraphKind::Prefill {
            chosen_prefill = Some((plan.token_capacity, plan.origin));
            break;
        }
        let f = Fence(s.submitted.0 + 1);
        s.commit(&plan, f).unwrap();
        s.advance_to(s.now_ns + 20 * MS).unwrap();
        complete_timed(&mut s, &plan, f, 1, true, gpu_time(20 * MS));
    }
    assert_eq!(
        chosen_prefill,
        Some((4096, PlanOrigin::Discovery)),
        "fast GPUs must still discover Prefill(4096) immediately under upward extrapolation"
    );
}

#[test]
fn cold_seed_missing_gpu_timing_yields_to_waiting_decoder_then_retries_and_no_deadlock() {
    use crate::execution::GraphDescriptor;

    let build = || {
        let mut s = RequestScheduler::new(
            [1; 32],
            SchedulerLimits {
                max_active: 8,
                request_slots: 8,
                max_sequence_tokens: 16_384,
                prefill_chunk_size: 4096,
                pages: 4096,
                snapshots: 64,
            },
            SchedulerCapabilities {
                completion_token_capacity: 1,
                vocabulary: 1024,
                page_tokens: 128,
                vision: crate::model::VisionCapabilities::disabled(),
                extra_features_per_image: 0,
                draft_pages_per_request: 0,
                completion_inputs: vec![],
                async_grammar_graphs: vec![],
                speculative_allocations: vec![],
                state_rows_per_request: None,
                core_parameters: vec![],
            },
        )
        .unwrap();
        s.prefill_graphs(&[128, 4096]).unwrap();
        s.graph_durations(&[
            GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
                name: "init-8".into(), kind: GraphKind::Init, sampling_mode: SamplingMode::General,
                confidence_width: 0, draft_tokens: 0, handle: 1, batch_capacity: 8, token_capacity: 1,
                packed_token_capacity: 0, prefill_capacity: 0, estimated_duration_ns: 0,
                input_bindings: vec![], tuned_bindings: vec![],
            },
            GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
                name: "snap-8".into(), kind: GraphKind::Snapshot, sampling_mode: SamplingMode::General,
                confidence_width: 0, draft_tokens: 0, handle: 2, batch_capacity: 8, token_capacity: 1,
                packed_token_capacity: 0, prefill_capacity: 0, estimated_duration_ns: 0,
                input_bindings: vec![], tuned_bindings: vec![],
            },
            GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
                name: "decode-1".into(), kind: GraphKind::Decode, sampling_mode: SamplingMode::General,
                confidence_width: 0, draft_tokens: 0, handle: 11, batch_capacity: 1, token_capacity: 1,
                packed_token_capacity: 0, prefill_capacity: 0, estimated_duration_ns: 0,
                input_bindings: vec![], tuned_bindings: vec![],
            },
            GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
                name: "prefill-128".into(), kind: GraphKind::Prefill, sampling_mode: SamplingMode::General,
                confidence_width: 0, draft_tokens: 0, handle: 101, batch_capacity: 1, token_capacity: 128,
                packed_token_capacity: 0, prefill_capacity: 0, estimated_duration_ns: 0,
                input_bindings: vec![], tuned_bindings: vec![],
            },
            GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
                name: "prefill-4096".into(), kind: GraphKind::Prefill, sampling_mode: SamplingMode::General,
                confidence_width: 0, draft_tokens: 0, handle: 102, batch_capacity: 1, token_capacity: 4096,
                packed_token_capacity: 0, prefill_capacity: 0, estimated_duration_ns: 0,
                input_bindings: vec![], tuned_bindings: vec![],
            },
        ])
        .unwrap();
        set_cost(&mut s, GraphKind::Init, 8, 1, 5 * MS);
        set_cost(&mut s, GraphKind::Snapshot, 8, 1, 2 * MS);
        set_cost(&mut s, GraphKind::Decode, 1, 1, 20 * MS);
        s
    };

    // Part 1: Miss #1 (missing GPU timing) yields to waiting decoder (even with a newcomer Init
    // in flight), retries Prefill(128) after Decode completes, and a valid GPU sample transitions
    // directly to measured + upward secant pricing.
    let mut s = build();
    let decoder = add(&mut s, 1, 256, 64);
    ready(&mut s, &[decoder]);
    let now = s.now_ns;
    s.request_mut(decoder).unwrap().accounting.last_output_ns = Some(now);
    let prompt = add(&mut s, 2, 4096, 16);
    initialize(&mut s, prompt);

    let p1 = s.plan().unwrap();
    assert_eq!((p1.kind, p1.token_capacity, p1.origin), (GraphKind::Prefill, 128, PlanOrigin::Discovery));
    let f1 = Fence(s.submitted.0 + 1);
    s.commit(&p1, f1).unwrap();
    s.advance_to(s.now_ns + 50 * MS).unwrap();
    complete_timed(&mut s, &p1, f1, 0, true, ExecutionTiming::default());
    assert_eq!(s.request(prompt).unwrap().consumed_tokens, 128);
    assert!(!s.costs.has_measured_prefill_peer(GraphKind::Prefill));
    assert!(s.costs.prefill_discovery_availability().ordinary_cold_seed_backed_off);

    // Add a newcomer prompt in Init: Init must run as Ordinary (not horizon=0 Discovery) and must
    // NOT clear cold-seed backoff, so Decode runs before any Prefill(128) retry.
    let newcomer = add(&mut s, 3, 4096, 16);
    let p_init = s.plan().unwrap();
    assert_eq!(p_init.kind, GraphKind::Init);
    assert_eq!(p_init.origin, PlanOrigin::Ordinary);
    assert!(p_init.estimated_duration_ns() > 0, "Init must not inherit horizon=0 from backed-off cold seed");
    let fi = Fence(s.submitted.0 + 1);
    s.commit(&p_init, fi).unwrap();
    s.advance_to(s.now_ns + 5 * MS).unwrap();
    complete_timed(&mut s, &p_init, fi, 0, true, gpu_time(5 * MS));
    assert!(s.costs.prefill_discovery_availability().ordinary_cold_seed_backed_off);

    let p2 = s.plan().unwrap();
    assert_eq!(p2.kind, GraphKind::Decode, "backed-off cold seed must yield to waiting decoder");
    let f2 = Fence(s.submitted.0 + 1);
    s.commit(&p2, f2).unwrap();
    s.advance_to(s.now_ns + 20 * MS).unwrap();
    complete_timed(&mut s, &p2, f2, 1, true, gpu_time(20 * MS));
    assert!(!s.costs.prefill_discovery_availability().ordinary_cold_seed_backed_off);

    // Retry Prefill(128) with a valid positive GPU sample -> records timing and enables upward secant.
    let _ = newcomer;
    let p3 = s.plan().unwrap();
    assert_eq!((p3.kind, p3.token_capacity, p3.origin), (GraphKind::Prefill, 128, PlanOrigin::Discovery));
    let f3 = Fence(s.submitted.0 + 1);
    s.commit(&p3, f3).unwrap();
    s.advance_to(s.now_ns + 100 * MS).unwrap();
    complete_timed(&mut s, &p3, f3, 0, true, gpu_time(100 * MS));
    assert!(s.costs.has_measured_prefill_peer(GraphKind::Prefill));
    assert!(
        s.costs
            .interpolated_prefill_duration(GraphKind::Prefill, 4096, 3840, 256)
            .is_some_and(|ns| ns > 100 * MS),
        "valid seed timing must establish upward-secant pricing for larger unmeasured prefill"
    );

    // Part 2: Bounded escalation under persistently missing/zero GPU timing:
    // Miss #1 -> Decode -> retry Prefill(128) -> Miss #2 (zero) -> Decode -> escalates to nat_fit (4096).
    let mut esc = build();
    let d_esc = add(&mut esc, 10, 256, 64);
    ready(&mut esc, &[d_esc]);
    let p_esc = add(&mut esc, 11, 4096, 16);
    initialize(&mut esc, p_esc);
    for miss_timing in [ExecutionTiming::default(), gpu_time(0)] {
        let seed_plan = esc.plan().unwrap();
        assert_eq!((seed_plan.kind, seed_plan.token_capacity), (GraphKind::Prefill, 128));
        let f = Fence(esc.submitted.0 + 1);
        esc.commit(&seed_plan, f).unwrap();
        esc.advance_to(esc.now_ns + 40 * MS).unwrap();
        complete_timed(&mut esc, &seed_plan, f, 0, true, miss_timing);

        let dec_plan = esc.plan().unwrap();
        assert_eq!(dec_plan.kind, GraphKind::Decode, "each failed cold seed must yield to waiting decoder");
        let fd = Fence(esc.submitted.0 + 1);
        esc.commit(&dec_plan, fd).unwrap();
        esc.advance_to(esc.now_ns + 20 * MS).unwrap();
        complete_timed(&mut esc, &dec_plan, fd, 1, true, gpu_time(20 * MS));
    }
    let escalated = esc.plan().unwrap();
    assert_eq!(
        (escalated.kind, escalated.token_capacity, escalated.origin),
        (GraphKind::Prefill, 4096, PlanOrigin::Discovery),
        "after two consecutive unmeasured cold-seed failures, discovery must escalate to natural fit"
    );

    // Part 3: Active age price (> 0) with backoff armed and ALL age-priced lanes INELIGIBLE
    // must still emit the cold seed Prefill(128) (zero deadlock!).
    let mut live = build();
    let d_live = add(&mut live, 20, 256, 64);
    ready(&mut live, &[d_live]);
    let p_live = add(&mut live, 21, 4096, 16);
    initialize(&mut live, p_live);
    let seed_live = live.plan().unwrap();
    assert_eq!((seed_live.kind, seed_live.token_capacity), (GraphKind::Prefill, 128));
    let fl = Fence(live.submitted.0 + 1);
    live.commit(&seed_live, fl).unwrap();
    live.advance_to(live.now_ns + 40 * MS).unwrap();
    complete_timed(&mut live, &seed_live, fl, 0, true, ExecutionTiming::default());
    assert!(live.costs.prefill_discovery_availability().ordinary_cold_seed_backed_off);
    assert_eq!(live.plan().unwrap().kind, GraphKind::Decode, "negative control: eligible decoder wins while backed off");
    // Make the active decoder ineligible while keeping it resident (so age_price > 0.0 remains active).
    live.request_mut(d_live).unwrap().pending = 2;
    assert!(live.has_active_age_priced_stream());
    let next = live.plan().expect("backed-off cold seed must remain runnable when no service lane is eligible");
    assert_eq!(
        (next.kind, next.token_capacity),
        (GraphKind::Prefill, 128),
        "with active age price and no eligible service candidate, cold seed 128 must still run"
    );
}

#[test]
fn cold_seed_backoff_prompt_only_mixed_speculative_terminal_boundary_and_forced_plan() {
    use crate::execution::GraphDescriptor;

    // 1. Prompt-only Mixed must NOT clear cold-seed backoff; decode-bearing Mixed MUST clear it;
    //    forced phase_plan(Prefill) must NOT arm cold-seed backoff.
    let mut s = RequestScheduler::new(
        [1; 32],
        SchedulerLimits {
            max_active: 8,
            request_slots: 8,
            max_sequence_tokens: 16_384,
            prefill_chunk_size: 4096,
            pages: 4096,
            snapshots: 64,
        },
        SchedulerCapabilities {
            completion_token_capacity: 1,
            vocabulary: 1024,
            page_tokens: 128,
            vision: crate::model::VisionCapabilities::disabled(),
            extra_features_per_image: 0,
            draft_pages_per_request: 0,
            completion_inputs: vec![],
            async_grammar_graphs: vec![],
            speculative_allocations: vec![],
            state_rows_per_request: None,
            core_parameters: vec![],
        },
    )
    .unwrap();
    s.prefill_graphs(&[128, 4096]).unwrap();
    s.mixed_graphs(&[(2, 1, 256)]).unwrap();
    s.graph_durations(&[
        GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
            name: "init-8".into(), kind: GraphKind::Init, sampling_mode: SamplingMode::General,
            confidence_width: 0, draft_tokens: 0, handle: 1, batch_capacity: 8, token_capacity: 1,
            packed_token_capacity: 0, prefill_capacity: 0, estimated_duration_ns: 0,
            input_bindings: vec![], tuned_bindings: vec![],
        },
        GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
            name: "snap-8".into(), kind: GraphKind::Snapshot, sampling_mode: SamplingMode::General,
            confidence_width: 0, draft_tokens: 0, handle: 2, batch_capacity: 8, token_capacity: 1,
            packed_token_capacity: 0, prefill_capacity: 0, estimated_duration_ns: 0,
            input_bindings: vec![], tuned_bindings: vec![],
        },
        GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
            name: "decode-1".into(), kind: GraphKind::Decode, sampling_mode: SamplingMode::General,
            confidence_width: 0, draft_tokens: 0, handle: 11, batch_capacity: 1, token_capacity: 1,
            packed_token_capacity: 0, prefill_capacity: 0, estimated_duration_ns: 0,
            input_bindings: vec![], tuned_bindings: vec![],
        },
        GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
            name: "prefill-128".into(), kind: GraphKind::Prefill, sampling_mode: SamplingMode::General,
            confidence_width: 0, draft_tokens: 0, handle: 101, batch_capacity: 1, token_capacity: 128,
            packed_token_capacity: 0, prefill_capacity: 0, estimated_duration_ns: 0,
            input_bindings: vec![], tuned_bindings: vec![],
        },
        GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
            name: "prefill-4096".into(), kind: GraphKind::Prefill, sampling_mode: SamplingMode::General,
            confidence_width: 0, draft_tokens: 0, handle: 102, batch_capacity: 1, token_capacity: 4096,
            packed_token_capacity: 0, prefill_capacity: 0, estimated_duration_ns: 0,
            input_bindings: vec![], tuned_bindings: vec![],
        },
        GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
            name: "mixed-2-256".into(), kind: GraphKind::Mixed, sampling_mode: SamplingMode::General,
            confidence_width: 0, draft_tokens: 0, handle: 201, batch_capacity: 2, token_capacity: 1,
            packed_token_capacity: 0, prefill_capacity: 256, estimated_duration_ns: 0,
            input_bindings: vec![], tuned_bindings: vec![],
        },
    ])
    .unwrap();
    set_cost(&mut s, GraphKind::Init, 8, 1, MS);
    set_cost(&mut s, GraphKind::Snapshot, 8, 1, 2 * MS);
    set_cost(&mut s, GraphKind::Decode, 1, 1, 20 * MS);

    let dec = add(&mut s, 1, 256, 64);
    ready(&mut s, &[dec]);
    let prompt = add(&mut s, 2, 4096, 16);
    initialize(&mut s, prompt);

    // Forced phase_plan(Prefill) with missing timing must NOT arm cold-seed backoff.
    let forced = s.phase_plan(GraphKind::Prefill, Some(prompt));
    assert!(!forced.cold_seed_prefill);
    let ff = Fence(s.submitted.0 + 1);
    s.commit(&forced, ff).unwrap();
    s.advance_to(s.now_ns + 10 * MS).unwrap();
    complete_timed(&mut s, &forced, ff, 0, true, ExecutionTiming::default());
    assert!(!s.costs.prefill_discovery_availability().ordinary_cold_seed_backed_off);

    // Observe a prompt-only Mixed step while backoff is armed: backoff MUST remain armed!
    s.costs.arm_cold_seed_backoff(GraphKind::Prefill);
    let prompt_only_mixed = ScheduledStep {
        kind: GraphKind::Mixed,
        draft_tokens: 0,
        batch_capacity: 2,
        token_capacity: 1,
        packed_token_capacity: 0,
        mixed: Some(MixedStep { prefill_capacity: 256, prefill_row: Some(0), speculative: false }),
        lanes: vec![ScheduledLane { request: prompt, start_position: 128, tokens: 256 }],
        requires_feedback: true,
    };
    s.costs.observe(&prompt_only_mixed, gpu_time(30 * MS));
    assert!(
        s.costs.prefill_discovery_availability().ordinary_cold_seed_backed_off,
        "prompt-only Mixed completion must NOT clear cold-seed backoff"
    );
    // Also verify a prompt-only Mixed candidate does NOT count as an age-priced service candidate.
    let prompt_only_cand = Candidate {
        host_lengths: None, draft_tokens: 0, kind: GraphKind::Mixed, mask: 1u64 << prompt.slot,
        batch: 2, capacity: 1, packed_token_capacity: 0, prefill_capacity: 256,
        prefill_slot: Some(prompt.slot as usize), work: 256, duration_ns: 30 * MS,
        rate: ValueRate::new(30 * MS, 1.0, 1.0), feedback: false, cold_seed_prefill: false,
    };
    assert!(!s.candidate_services_age_priced_lane(&prompt_only_cand));

    // A genuine decode-bearing Mixed candidate DOES qualify and its completion DOES clear backoff.
    let decode_mixed_cand = Candidate {
        mask: (1u64 << prompt.slot) | (1u64 << dec.slot),
        ..prompt_only_cand
    };
    assert!(s.candidate_services_age_priced_lane(&decode_mixed_cand));
    let decode_mixed_step = ScheduledStep {
        mixed: Some(MixedStep { prefill_capacity: 256, prefill_row: Some(1), speculative: false }),
        lanes: vec![
            ScheduledLane { request: dec, start_position: 256, tokens: 1 },
            ScheduledLane { request: prompt, start_position: 128, tokens: 256 },
        ],
        ..prompt_only_mixed
    };
    s.costs.observe(&decode_mixed_step, gpu_time(35 * MS));
    assert!(
        !s.costs.prefill_discovery_availability().ordinary_cold_seed_backed_off,
        "decode-bearing Mixed completion must clear cold-seed backoff"
    );

    // 2. Speculative-only decoder (no Decode graph in catalog): cold-seed backoff must yield to Speculative
    //    and clear on Speculative completion.
    let mut spec = engine(2, true);
    spec.prefill_graphs(&[128, 512]).unwrap();
    let mut sgraphs = super::tests::duration_graphs(2);
    sgraphs.retain(|g| g.kind != GraphKind::Decode);
    for g in &mut sgraphs {
        if g.kind == GraphKind::Prefill {
            g.estimated_duration_ns = 0;
        }
    }
    spec.graph_durations(&sgraphs).unwrap();
    set_cost(&mut spec, GraphKind::Init, 2, 1, MS);
    set_cost(&mut spec, GraphKind::Snapshot, 2, 1, MS);
    for &(batch, ref widths) in &spec.speculative_catalog.clone() {
        for &w in widths {
            let step = ScheduledStep {
                kind: GraphKind::Speculative,
                draft_tokens: w - 1,
                batch_capacity: batch,
                token_capacity: w,
                packed_token_capacity: batch * w,
                mixed: None,
                lanes: vec![],
                requires_feedback: false,
            };
            spec.costs.set_measured(&step, 20 * MS);
        }
    }
    let sd = add(&mut spec, 1, 128, 64);
    ready(&mut spec, &[sd]);
    let sp = add(&mut spec, 2, 4096, 16);
    initialize(&mut spec, sp);
    let sp1 = spec.plan().unwrap();
    assert_eq!((sp1.kind, sp1.token_capacity), (GraphKind::Prefill, 128));
    let fs1 = Fence(spec.submitted.0 + 1);
    spec.commit(&sp1, fs1).unwrap();
    spec.advance_to(spec.now_ns + 40 * MS).unwrap();
    complete_timed(&mut spec, &sp1, fs1, 0, true, ExecutionTiming::default());
    assert!(spec.costs.prefill_discovery_availability().ordinary_cold_seed_backed_off);

    let sp2 = spec.plan().unwrap();
    assert_eq!(sp2.kind, GraphKind::Speculative, "backed-off cold seed must yield to Speculative decoder");
    let fs2 = Fence(spec.submitted.0 + 1);
    spec.commit(&sp2, fs2).unwrap();
    spec.advance_to(spec.now_ns + 20 * MS).unwrap();
    complete_timed(&mut spec, &sp2, fs2, 1, true, gpu_time(20 * MS));
    assert!(!spec.costs.prefill_discovery_availability().ordinary_cold_seed_backed_off);

    // 3. Terminal boundary-capture Snapshot (boundary_capture.resume == RequestPhase::Snapshot)
    //    clears cold-seed backoff, whereas an interior-anchor Snapshot (resume == Prefill) does NOT.
    let mut tb = engine(2, false);
    set_cost(&mut tb, GraphKind::Snapshot, 2, 1, MS / 10);
    set_cost(&mut tb, GraphKind::Snapshot, 1, 1, MS / 10);
    let h_int = tb
        .admit(RequestSpec {
            prompt: vec![1; 1024],
            message_boundaries: vec![512],
            conditioning: vec![],
            max_new_tokens: 16,
            grammar_constrained: false,
            prompt_logprobs: false,
            prefill_only: false,
            growable_output: false,
            preserve_message_anchor: true,
            cache_write_policy: Default::default(),
        })
        .unwrap();
    execute_phase(&mut tb, GraphKind::Init, h_int);
    let pre_int = tb.phase_plan(GraphKind::Prefill, Some(h_int));
    let f_pre = Fence(tb.submitted.0 + 1);
    tb.commit(&pre_int, f_pre).unwrap();
    complete_timed(&mut tb, &pre_int, f_pre, 0, false, gpu_time(10 * MS));
    assert_eq!(tb.request(h_int).unwrap().phase, RequestPhase::Snapshot);
    assert_eq!(tb.request(h_int).unwrap().boundary_capture.unwrap().resume, RequestPhase::Prefill);
    tb.costs.arm_cold_seed_backoff(GraphKind::Prefill);
    let snap_int = tb.phase_plan(GraphKind::Snapshot, Some(h_int));
    let f_si = Fence(tb.submitted.0 + 1);
    tb.commit(&snap_int, f_si).unwrap();
    complete_timed(&mut tb, &snap_int, f_si, 0, false, gpu_time(MS));
    assert!(
        tb.costs.prefill_discovery_availability().ordinary_cold_seed_backed_off,
        "interior-anchor Snapshot (resume == Prefill) must NOT clear cold-seed backoff"
    );

    let h_term = tb
        .admit(RequestSpec {
            prompt: vec![2; 128],
            message_boundaries: vec![128],
            conditioning: vec![],
            max_new_tokens: 1,
            grammar_constrained: false,
            prompt_logprobs: false,
            prefill_only: false,
            growable_output: false,
            preserve_message_anchor: true,
            cache_write_policy: Default::default(),
        })
        .unwrap();
    execute_phase(&mut tb, GraphKind::Init, h_term);
    let pre_t = tb.phase_plan(GraphKind::Prefill, Some(h_term));
    let f_pt = Fence(tb.submitted.0 + 1);
    tb.commit(&pre_t, f_pt).unwrap();
    complete_timed(&mut tb, &pre_t, f_pt, 1, true, gpu_time(10 * MS));
    assert_eq!(tb.request(h_term).unwrap().phase, RequestPhase::Snapshot);
    assert!(matches!(
        tb.request(h_term).unwrap().boundary_capture.unwrap().resume,
        RequestPhase::Snapshot | RequestPhase::Finishing
    ));
    tb.costs.arm_cold_seed_backoff(GraphKind::Prefill);
    let snap_t = tb.phase_plan(GraphKind::Snapshot, Some(h_term));
    let f_st = Fence(tb.submitted.0 + 1);
    tb.commit(&snap_t, f_st).unwrap();
    complete_timed(&mut tb, &snap_t, f_st, 0, true, gpu_time(MS));
    assert!(
        !tb.costs.prefill_discovery_availability().ordinary_cold_seed_backed_off,
        "terminal boundary-capture Snapshot must clear cold-seed backoff"
    );
}

#[test]
fn throughput_preset_with_terminal_cleanup_activates_cold_seed_and_backoff_yields() {
    use crate::execution::GraphDescriptor;

    let mut s = RequestScheduler::new(
        [1; 32],
        SchedulerLimits {
            max_active: 8,
            request_slots: 8,
            max_sequence_tokens: 32_768,
            prefill_chunk_size: 4096,
            pages: 4096,
            snapshots: 64,
        },
        SchedulerCapabilities {
            completion_token_capacity: 1,
            vocabulary: 1024,
            page_tokens: 128,
            vision: crate::model::VisionCapabilities::disabled(),
            extra_features_per_image: 0,
            draft_pages_per_request: 0,
            completion_inputs: vec![],
            async_grammar_graphs: vec![],
            speculative_allocations: vec![],
            state_rows_per_request: None,
            core_parameters: vec![],
        },
    )
    .unwrap();
    s.configure_policy(PolicyConfig::throughput()).unwrap();
    s.prefill_graphs(&[128, 4096]).unwrap();
    s.graph_durations(&[
        GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
            name: "init-8".into(), kind: GraphKind::Init, sampling_mode: SamplingMode::General,
            confidence_width: 0, draft_tokens: 0, handle: 1, batch_capacity: 8, token_capacity: 1,
            packed_token_capacity: 0, prefill_capacity: 0, estimated_duration_ns: 0,
            input_bindings: vec![], tuned_bindings: vec![],
        },
        GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
            name: "snap-8".into(), kind: GraphKind::Snapshot, sampling_mode: SamplingMode::General,
            confidence_width: 0, draft_tokens: 0, handle: 2, batch_capacity: 8, token_capacity: 1,
            packed_token_capacity: 0, prefill_capacity: 0, estimated_duration_ns: 0,
            input_bindings: vec![], tuned_bindings: vec![],
        },
        GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
            name: "decode-1".into(), kind: GraphKind::Decode, sampling_mode: SamplingMode::General,
            confidence_width: 0, draft_tokens: 0, handle: 11, batch_capacity: 1, token_capacity: 1,
            packed_token_capacity: 0, prefill_capacity: 0, estimated_duration_ns: 0,
            input_bindings: vec![], tuned_bindings: vec![],
        },
        GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
            name: "prefill-128".into(), kind: GraphKind::Prefill, sampling_mode: SamplingMode::General,
            confidence_width: 0, draft_tokens: 0, handle: 101, batch_capacity: 1, token_capacity: 128,
            packed_token_capacity: 0, prefill_capacity: 0, estimated_duration_ns: 0,
            input_bindings: vec![], tuned_bindings: vec![],
        },
        GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
            name: "prefill-4096".into(), kind: GraphKind::Prefill, sampling_mode: SamplingMode::General,
            confidence_width: 0, draft_tokens: 0, handle: 102, batch_capacity: 1, token_capacity: 4096,
            packed_token_capacity: 0, prefill_capacity: 0, estimated_duration_ns: 0,
            input_bindings: vec![], tuned_bindings: vec![],
        },
    ])
    .unwrap();
    set_cost(&mut s, GraphKind::Init, 8, 1, MS);
    set_cost(&mut s, GraphKind::Snapshot, 8, 1, 2 * MS);
    set_cost(&mut s, GraphKind::Decode, 1, 1, 20 * MS);

    // Advance one finished request cleanly into terminal Snapshot cleanup under
    // PolicyConfig::throughput() (decode_age_price == 0.0, terminal_age_price == 1.0)
    // with no active decoders and Prefill still unmeasured.
    let cleanup = add(&mut s, 1, 128, 1);
    execute_phase(&mut s, GraphKind::Init, cleanup);
    let pre = s.phase_plan(GraphKind::Prefill, Some(cleanup));
    let fp = Fence(s.submitted.0 + 1);
    s.commit(&pre, fp).unwrap();
    s.advance_to(s.now_ns + 10 * MS).unwrap();
    complete_timed(&mut s, &pre, fp, 1, true, ExecutionTiming::default());
    assert_eq!(s.request(cleanup).unwrap().phase, RequestPhase::Snapshot);
    assert!(!s.costs.has_measured_prefill_peer(GraphKind::Prefill));
    let prompt = add(&mut s, 2, 16_384, 16);
    initialize(&mut s, prompt);

    // Terminal cleanup keeps terminal_age_price = 1.0, so cold-seed discovery admits 128 rather than 4096.
    let p1 = s.plan().unwrap();
    assert_eq!(
        (p1.kind, p1.token_capacity, p1.origin),
        (GraphKind::Prefill, 128, PlanOrigin::Discovery),
        "throughput preset with active terminal cleanup must seed 128 while terminal_age_price > 0"
    );

    // If that cold seed returns missing GPU timing, it yields to the terminal cleanup Snapshot,
    // which completes, clears backoff, and lets prefill proceed on the next pass.
    let f1 = Fence(s.submitted.0 + 1);
    s.commit(&p1, f1).unwrap();
    s.advance_to(s.now_ns + 50 * MS).unwrap();
    complete_timed(&mut s, &p1, f1, 0, true, ExecutionTiming::default());

    let p2 = s.plan().unwrap();
    assert_eq!(p2.kind, GraphKind::Snapshot, "backed-off cold seed must yield to waiting terminal cleanup");
    let f2 = Fence(s.submitted.0 + 1);
    s.commit(&p2, f2).unwrap();
    s.advance_to(s.now_ns + 2 * MS).unwrap();
    complete_timed(&mut s, &p2, f2, 0, true, gpu_time(2 * MS));
    assert!(s.request(cleanup).is_err(), "terminal cleanup request should finish and retire");
    assert!(
        !s.costs.prefill_discovery_availability().ordinary_cold_seed_backed_off,
        "terminal endpoint Snapshot completion must clear cold-seed backoff"
    );

    // Once terminal cleanup retires, no age-priced lane remains under throughput preset,
    // so natural-fit discovery (4096) applies directly.
    let p3 = s.plan().unwrap();
    assert_eq!((p3.kind, p3.token_capacity), (GraphKind::Prefill, 4096));
}

#[test]
fn packed_prefill_honors_active_age_cold_seed_backoff_and_upward_secant_guard() {
    use crate::execution::GraphDescriptor;

    let build = |solo_caps: &[usize], packed_shapes: &[(GraphKind, usize, usize, usize)]| {
        let mut s = RequestScheduler::new(
            [1; 32],
            SchedulerLimits {
                max_active: 16,
                request_slots: 16,
                max_sequence_tokens: 16_384,
                prefill_chunk_size: 2048,
                pages: 4096,
                snapshots: 64,
            },
            SchedulerCapabilities {
                completion_token_capacity: 1,
                vocabulary: 1024,
                page_tokens: 128,
                vision: crate::model::VisionCapabilities::disabled(),
                extra_features_per_image: 0,
                draft_pages_per_request: 0,
                completion_inputs: vec![],
                async_grammar_graphs: vec![],
                speculative_allocations: vec![],
                state_rows_per_request: None,
                core_parameters: vec![],
            },
        )
        .unwrap();
        s.prefill_graphs(solo_caps).unwrap();
        s.terminal_prefill_graphs(solo_caps).unwrap();
        s.packed_prefill_graphs(packed_shapes).unwrap();
        let mut graphs = vec![
            GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
                name: "init-16".into(), kind: GraphKind::Init, sampling_mode: SamplingMode::General,
                confidence_width: 0, draft_tokens: 0, handle: 1, batch_capacity: 16, token_capacity: 1,
                packed_token_capacity: 0, prefill_capacity: 0, estimated_duration_ns: 0,
                input_bindings: vec![], tuned_bindings: vec![],
            },
            GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
                name: "snap-16".into(), kind: GraphKind::Snapshot, sampling_mode: SamplingMode::General,
                confidence_width: 0, draft_tokens: 0, handle: 2, batch_capacity: 16, token_capacity: 1,
                packed_token_capacity: 0, prefill_capacity: 0, estimated_duration_ns: 0,
                input_bindings: vec![], tuned_bindings: vec![],
            },
            GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
                name: "decode-2".into(), kind: GraphKind::Decode, sampling_mode: SamplingMode::General,
                confidence_width: 0, draft_tokens: 0, handle: 12, batch_capacity: 2, token_capacity: 1,
                packed_token_capacity: 0, prefill_capacity: 0, estimated_duration_ns: 0,
                input_bindings: vec![], tuned_bindings: vec![],
            },
        ];
        for &c in solo_caps {
            graphs.push(GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
                name: format!("prefill-{c}"), kind: GraphKind::Prefill, sampling_mode: SamplingMode::General,
                confidence_width: 0, draft_tokens: 0, handle: 100 + c, batch_capacity: 1, token_capacity: c,
                packed_token_capacity: 0, prefill_capacity: 0, estimated_duration_ns: 0,
                input_bindings: vec![], tuned_bindings: vec![],
            });
            graphs.push(GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
                name: format!("tprefill-{c}"), kind: GraphKind::TerminalPrefill, sampling_mode: SamplingMode::General,
                confidence_width: 0, draft_tokens: 0, handle: 1000 + c, batch_capacity: 1, token_capacity: c,
                packed_token_capacity: 0, prefill_capacity: 0, estimated_duration_ns: 0,
                input_bindings: vec![], tuned_bindings: vec![],
            });
        }
        for (idx, &(kind, batch, width, packed)) in packed_shapes.iter().enumerate() {
            graphs.push(GraphDescriptor { grammar_delivery: false, output_bindings: vec![],
                name: format!("packed-{idx}-{batch}-{width}-{packed}"), kind,
                sampling_mode: SamplingMode::General, confidence_width: 0, draft_tokens: 0,
                handle: 2000 + idx, batch_capacity: batch, token_capacity: width,
                packed_token_capacity: packed, prefill_capacity: 0, estimated_duration_ns: 0,
                input_bindings: vec![], tuned_bindings: vec![],
            });
        }
        s.graph_durations(&graphs).unwrap();
        set_cost(&mut s, GraphKind::Init, 16, 1, 2 * MS);
        set_cost(&mut s, GraphKind::Snapshot, 16, 1, 2 * MS);
        set_cost(&mut s, GraphKind::Decode, 2, 1, 45 * MS);
        s
    };

    // 1. Active decoders + unmeasured solo & packed prefill: solo TerminalPrefill(128) seeds
    //    instead of jumping directly to unmeasured packed (4, 128, 512) or (16, 128, 2048).
    let packed_catalog = [
        (GraphKind::TerminalPrefill, 4, 128, 512),
        (GraphKind::TerminalPrefill, 8, 128, 1024),
        (GraphKind::TerminalPrefill, 16, 128, 2048),
    ];
    let mut s = build(&[128, 256, 512, 2048], &packed_catalog);
    let d0 = add(&mut s, 1, 256, 64);
    let d1 = add(&mut s, 2, 256, 64);
    let now = s.now_ns;
    for h in [d0, d1] {
        let r = s.request_mut(h).unwrap();
        r.phase = RequestPhase::Decode;
        r.consumed_tokens = 256;
        r.scheduled_consumed = 256;
        r.generated_tokens = 1;
        r.accounting.last_output_ns = Some(now);
    }
    assert!(!s.costs.has_measured_prefill_peer(GraphKind::TerminalPrefill));
    for id in 10..20 {
        let p = add(&mut s, id, 128, 16);
        initialize(&mut s, p);
    }
    let first = s.plan().unwrap();
    assert_eq!(
        (first.kind, first.batch_capacity, first.token_capacity, first.origin),
        (GraphKind::TerminalPrefill, 1, 128, PlanOrigin::Discovery),
        "cold start under active decoders must seed solo 128 before unmeasured packed shapes"
    );

    // Complete solo seed at 95ms -> upward secant prices packed 512 at 245ms and packed 2048 at 845ms.
    let f1 = Fence(s.submitted.0 + 1);
    s.commit(&first, f1).unwrap();
    s.advance_to(s.now_ns + 95 * MS).unwrap();
    complete_timed(&mut s, &first, f1, 1, true, gpu_time(95 * MS));
    assert!(s.costs.has_measured_prefill_peer(GraphKind::TerminalPrefill));

    let mut next_packed = None;
    for _ in 0..20 {
        let plan = s.plan().unwrap();
        if plan.kind == GraphKind::TerminalPrefill && plan.batch_capacity >= 2 {
            next_packed = Some((plan.batch_capacity, plan.packed_token_capacity, plan.origin));
            break;
        }
        let dur = if plan.kind == GraphKind::Decode { 45 * MS } else { 95 * MS };
        let f = Fence(s.submitted.0 + 1);
        s.commit(&plan, f).unwrap();
        s.advance_to(s.now_ns + dur).unwrap();
        complete_timed(&mut s, &plan, f, 1, true, gpu_time(dur));
    }
    let (chosen_b, chosen_p, chosen_origin) =
        next_packed.expect("post-seed extrapolated packed prefill should be discovered");
    assert_eq!(chosen_origin, PlanOrigin::Discovery);
    assert!(
        chosen_p <= 1024,
        "upward secant must avoid unmeasured 2048-token packed stall while decoders wait (got B={chosen_b}, P={chosen_p})"
    );

    // 2. When a packed shape (2, 128, 256) is strictly smaller than solo (512), packed (2, 128, 256)
    //    serves as the cold seed, arms backoff on missing GPU timing, prevents Init from inheriting
    //    horizon=0, and yields to the waiting decoder.
    let mut s_small = build(
        &[512, 2048],
        &[
            (GraphKind::TerminalPrefill, 2, 128, 256),
            (GraphKind::TerminalPrefill, 4, 128, 512),
        ],
    );
    let sd0 = add(&mut s_small, 1, 256, 64);
    {
        let now = s_small.now_ns;
        let r = s_small.request_mut(sd0).unwrap();
        r.phase = RequestPhase::Decode;
        r.consumed_tokens = 256;
        r.scheduled_consumed = 256;
        r.generated_tokens = 1;
        r.accounting.last_output_ns = Some(now);
    }
    assert!(!s_small.costs.has_measured_prefill_peer(GraphKind::TerminalPrefill));
    let sp0 = add(&mut s_small, 2, 256, 16);
    let sp1 = add(&mut s_small, 3, 256, 16);
    initialize(&mut s_small, sp0);
    initialize(&mut s_small, sp1);
    let p_seed = s_small.plan().unwrap();
    assert_eq!(
        (p_seed.kind, p_seed.batch_capacity, p_seed.packed_token_capacity, p_seed.origin),
        (GraphKind::TerminalPrefill, 2, 256, PlanOrigin::Discovery),
        "packed 256 strictly smaller than solo 512 must be selected as cold seed"
    );
    let fs = Fence(s_small.submitted.0 + 1);
    s_small.commit(&p_seed, fs).unwrap();
    s_small.advance_to(s_small.now_ns + 50 * MS).unwrap();
    complete_timed(&mut s_small, &p_seed, fs, 0, true, ExecutionTiming::default());
    assert!(s_small.costs.prefill_discovery_availability().ordinary_cold_seed_backed_off);

    // Newcomer in Init must run with positive duration (not horizon=0) and not clear backoff;
    // then Decode wins ahead of retrying the backed-off packed seed.
    let sp2 = add(&mut s_small, 4, 256, 16);
    let sp3 = add(&mut s_small, 5, 256, 16);
    let p_init = s_small.plan().unwrap();
    assert_eq!(p_init.kind, GraphKind::Init);
    assert!(p_init.estimated_duration_ns() > 0, "Init must not inherit horizon=0 from backed-off packed seed");
    let fi = Fence(s_small.submitted.0 + 1);
    s_small.commit(&p_init, fi).unwrap();
    s_small.advance_to(s_small.now_ns + 2 * MS).unwrap();
    complete_timed(&mut s_small, &p_init, fi, 0, true, gpu_time(2 * MS));
    assert!(s_small.costs.prefill_discovery_availability().ordinary_cold_seed_backed_off);
    let _ = (sp2, sp3);
    let p_dec = s_small.plan().unwrap();
    assert_eq!(p_dec.kind, GraphKind::Decode, "backed-off packed cold seed must yield to waiting decoder");

    // 3. Pure concurrent short-prompt burst (no active decoders, age_price == 0.0) still discovers
    //    the full fitting packed shape immediately without cold-seed throttling.
    let mut burst = build(&[128, 256, 512, 2048], &packed_catalog);
    for id in 10..26 {
        let p = add(&mut burst, id, 128, 16);
        initialize(&mut burst, p);
    }
    let burst_plan = burst.plan().unwrap();
    assert_eq!(
        (burst_plan.kind, burst_plan.batch_capacity, burst_plan.packed_token_capacity),
        (GraphKind::TerminalPrefill, 16, 2048),
        "zero-age concurrent burst must preserve immediate full packed discovery"
    );
}

#[test]
fn open_reasoning_anchor_split_avoids_redundant_endpoint_and_tail_starvation() {
    fn mk_graph(kind: GraphKind, batch: usize, tokens: usize, ms: u64) -> crate::execution::GraphDescriptor {
        crate::execution::GraphDescriptor {
            tuned_bindings: vec![],
            confidence_width: 0,
            draft_tokens: if kind == GraphKind::Speculative { tokens.saturating_sub(1) } else { 0 },
            packed_token_capacity: if kind == GraphKind::Speculative { batch * tokens } else { 0 },
            name: format!("{kind:?}-{batch}-{tokens}"),
            kind,
            sampling_mode: SamplingMode::General,
            handle: 1,
            batch_capacity: batch,
            token_capacity: tokens,
            prefill_capacity: 0,
            estimated_duration_ns: ms * MS,
            input_bindings: vec![],
            output_bindings: vec![],
            grammar_delivery: false,
        }
    }

    for with_terminal in [false, true] {
        let mut s = RequestScheduler::new(
            [7; 32],
            SchedulerLimits {
                max_active: 4,
                request_slots: 4,
                max_sequence_tokens: 32768,
                prefill_chunk_size: 16384,
                pages: 2048,
                snapshots: 256,
            },
            SchedulerCapabilities {
                completion_token_capacity: 16,
                vocabulary: 1024,
                page_tokens: 64,
                vision: crate::model::VisionCapabilities::disabled(),
                extra_features_per_image: 0,
                draft_pages_per_request: 0,
                completion_inputs: vec![],
                speculative_allocations: vec![],
                core_parameters: vec![],
                state_rows_per_request: None,
                async_grammar_graphs: vec![],
            },
        )
        .unwrap();
        let prefill_caps = [128, 256, 512, 1024, 2048, 4096, 8192, 16384];
        let prefill_ms = [12, 14, 18, 26, 40, 70, 130, 230];
        s.prefill_graphs(&prefill_caps).unwrap();
        if with_terminal {
            s.terminal_prefill_graphs(&[256, 512, 1024, 2048, 4096, 8192, 16384]).unwrap();
        }
        s.enable_speculation(&[1, 4]).unwrap();
        s.configure_policy(PolicyConfig::default()).unwrap();

        let mut graphs = Vec::new();
        for (&cap, &ms) in prefill_caps.iter().zip(prefill_ms.iter()) {
            graphs.push(mk_graph(GraphKind::Prefill, 1, cap, ms));
            if with_terminal && cap >= 256 {
                graphs.push(mk_graph(GraphKind::TerminalPrefill, 1, cap, ms));
            }
        }
        for (kind, batch, cap, ms) in [
            (GraphKind::Init, 1, 1, 1),
            (GraphKind::Snapshot, 1, 1, 1),
            (GraphKind::Restore, 1, 1, 1),
            (GraphKind::Resume, 1, 1, 9),
            (GraphKind::Decode, 1, 1, 9),
            (GraphKind::Speculative, 1, 1, 9),
            (GraphKind::Speculative, 1, 4, 9),
            (GraphKind::Decode, 2, 1, 10),
            (GraphKind::Speculative, 2, 1, 10),
            (GraphKind::Speculative, 2, 4, 10),
        ] {
            graphs.push(mk_graph(kind, batch, cap, ms));
        }
        s.measured_graph_durations(&graphs).unwrap();

        let dec = add(&mut s, 1, 512, 1024);
        ready(&mut s, &[dec]);
        for _ in 0..10 {
            step(&mut s, 2);
        }
        let anchors_before = s.stats.checkpoint_anchor_captures;
        let endpoints_before = s.stats.checkpoint_endpoint_captures;

        let arrival_ns = s.now_ns;
        let req = s
            .admit(RequestSpec {
                prompt: vec![42; 1349],
                message_boundaries: vec![1348],
                conditioning: vec![],
                max_new_tokens: 256,
                grammar_constrained: false,
                prompt_logprobs: false,
                prefill_only: false,
                growable_output: false,
                preserve_message_anchor: true,
                cache_write_policy: Default::default(),
            })
            .unwrap();

        let mut ttft_ns = None;
        let mut saw_anchor_snapshot = false;
        let mut dec_steps_during_anchor_tail = 0usize;
        let mut saw_intermediate_terminal_prefill = false;

        for _ in 0..40 {
            let plan = s.plan().unwrap();
            let r_before = s.request(req).unwrap();
            if r_before.consumed_tokens == 1348 && ttft_ns.is_none() && plan.kind == GraphKind::Speculative {
                dec_steps_during_anchor_tail += 1;
            }
            if plan.kind == GraphKind::Snapshot && plan.lanes.iter().any(|l| l.request == req && l.start_position == 1348) {
                saw_anchor_snapshot = true;
            }
            let is_mid_terminal = plan.kind == GraphKind::TerminalPrefill
                && plan.lanes.iter().any(|l| l.request == req && (l.start_position as usize + l.tokens) < 1348);

            let fence = Fence(s.submitted.0 + 1);
            s.commit(&plan, fence).unwrap();
            s.advance_to(s.now_ns + plan.estimated_duration_ns()).unwrap();
            complete_timed(&mut s, &plan, fence, 2, true, gpu_time(plan.estimated_duration_ns()));

            if is_mid_terminal {
                saw_intermediate_terminal_prefill = true;
                assert_eq!(
                    s.request(req).unwrap().accounting.first_output_wait_ns,
                    arrival_ns,
                    "intermediate TerminalPrefill without checkpoint capture must preserve first_output_wait_ns"
                );
            }
            if ttft_ns.is_none() && s.request(req).unwrap().generated_tokens > 0 {
                ttft_ns = Some(s.now_ns - arrival_ns);
                assert_eq!(
                    s.request(req).unwrap().phase,
                    RequestPhase::Decode,
                    "open-reasoning prompt end must enter Decode directly without redundant Endpoint snapshot"
                );
            }
            if let Some(t0) = ttft_ns {
                if s.now_ns - arrival_ns > t0 + 25 * MS {
                    break;
                }
            }
        }

        assert!(saw_anchor_snapshot, "interior Anchor at 1348 must still be captured (term={with_terminal})");
        assert_eq!(
            dec_steps_during_anchor_tail, 0,
            "indivisible 1-token reasoning tail must not starve behind active decoder rounds (term={with_terminal})"
        );
        assert_eq!(
            s.stats.checkpoint_anchor_captures - anchors_before,
            1,
            "exactly one Anchor capture at raw_anchor=1348 (term={with_terminal})"
        );
        assert_eq!(
            s.stats.checkpoint_endpoint_captures - endpoints_before,
            0,
            "zero redundant Endpoint captures at prompt_tokens=1349 (term={with_terminal})"
        );
        assert!(
            ttft_ns.unwrap() <= 70 * MS,
            "simulated TTFT should stay <= 70ms (got {}ms, term={with_terminal})",
            ttft_ns.unwrap() / MS
        );
        let _ = saw_intermediate_terminal_prefill;
    }

    // Explicitly exercise intermediate TerminalPrefill(256) (when 256 + 128 = 13 ms is strictly
    // cheaper than TerminalPrefill(512) = 25 ms on a 323-token Anchor segment) and verify it
    // preserves first_output_wait_ns without checkpoint capture.
    let mut s = prefill_catalog_engine(
        SchedulerLimits {
            max_active: 2,
            request_slots: 2,
            max_sequence_tokens: 4096,
            prefill_chunk_size: 512,
            pages: 512,
            snapshots: 32,
        },
        &[128, 256, 512],
        &[256, 512],
        true,
        |cap| match cap {
            128 => 5 * MS,
            256 => 8 * MS,
            _ => 25 * MS,
        },
        |cap| if cap == 256 { 8 * MS } else { 25 * MS },
    );
    s.configure_policy(PolicyConfig::default()).unwrap();
    set_cost(&mut s, GraphKind::Decode, 1, 1, 9 * MS);
    set_cost(&mut s, GraphKind::Snapshot, 1, 1, MS);
    let dec = add(&mut s, 1, 64, 512);
    ready(&mut s, &[dec]);
    let arrival_ns = s.now_ns;
    let req = s
        .admit(RequestSpec {
            prompt: vec![42; 324],
            message_boundaries: vec![323],
            conditioning: vec![],
            max_new_tokens: 64,
            grammar_constrained: false,
            prompt_logprobs: false,
            prefill_only: false,
            growable_output: false,
            preserve_message_anchor: true,
            cache_write_policy: Default::default(),
        })
        .unwrap();
    initialize(&mut s, req);
    let mid = s.phase_plan(GraphKind::TerminalPrefill, Some(req));
    assert_eq!((mid.kind, mid.token_capacity, mid.lanes[0].tokens), (GraphKind::TerminalPrefill, 256, 256));
    let fence = Fence(s.submitted.0 + 1);
    s.commit(&mid, fence).unwrap();
    s.advance_to(s.now_ns + 8 * MS).unwrap();
    complete_timed(&mut s, &mid, fence, 0, true, gpu_time(8 * MS));
    assert_eq!(
        s.request(req).unwrap().accounting.first_output_wait_ns,
        arrival_ns,
        "intermediate TerminalPrefill without checkpoint capture must preserve first_output_wait_ns"
    );
}

#[test]
fn coalescing_indivisible_tail_receives_full_surplus_without_inflating_multi_chunk() {
    let mut s = interactive_engine(4, true);
    s.prefill_graphs(&[128, 256, 512, 1024, 2048, 4096]).unwrap();
    s.enable_speculation(&[1, 4]).unwrap();
    set_cost(&mut s, GraphKind::Speculative, 1, 4, 9 * MS);
    set_cost(&mut s, GraphKind::Speculative, 2, 4, 10 * MS);
    set_cost(&mut s, GraphKind::Snapshot, 1, 1, 1 * MS);
    for (cap, ms) in [(128, 12), (256, 14), (512, 18), (1024, 26), (2048, 40), (4096, 70)] {
        set_cost(&mut s, GraphKind::Prefill, 1, cap, ms * MS);
    }
    s.configure_policy(PolicyConfig::default()).unwrap();

    let dec = add(&mut s, 1, 256, 1024);
    ready(&mut s, &[dec]);

    let req = s
        .admit(RequestSpec {
            prompt: vec![7; 1349],
            message_boundaries: vec![1348],
            conditioning: vec![],
            max_new_tokens: 256,
            grammar_constrained: false,
            prompt_logprobs: false,
            prefill_only: false,
            growable_output: false,
            preserve_message_anchor: true,
            cache_write_policy: Default::default(),
        })
        .unwrap();
    initialize(&mut s, req);
    let slot = req.slot as usize;

    // 1. At start (remaining = 1349 > min_cap 128), amortized over initial_prefill = 1349.
    let base_log = s.coalescing_prefill_log_bonus(&mut super::policy::CurveCache::new(false))[slot];
    assert!(base_log.is_finite());

    // 2. Multi-chunk intermediate position (remaining = 325 > 128) keeps initial_prefill denominator.
    {
        let r = s.request_mut(req).unwrap();
        r.consumed_tokens = 1024;
        r.scheduled_consumed = 1024;
    }
    let mid_log = s.coalescing_prefill_log_bonus(&mut super::policy::CurveCache::new(false))[slot];
    assert!((mid_log - base_log).abs() < 1e-12);

    // 3. Before interior anchor cut (remaining = 69 <= 128, but cut = Some(1348) < 1349):
    //    not yet the completing tail, so keeps initial_prefill denominator.
    {
        let r = s.request_mut(req).unwrap();
        r.consumed_tokens = 1280;
        r.scheduled_consumed = 1280;
    }
    let pre_cut_log = s.coalescing_prefill_log_bonus(&mut super::policy::CurveCache::new(false))[slot];
    assert!((pre_cut_log - base_log).abs() < 1e-12);

    // 4. After interior anchor (remaining = 1 <= 128, no interior cut before prompt_tokens):
    //    indivisible completing tail receives full unlocked coalescing surplus (1349x per-token).
    {
        let r = s.request_mut(req).unwrap();
        r.consumed_tokens = 1348;
        r.scheduled_consumed = 1348;
    }
    let tail_log = s.coalescing_prefill_log_bonus(&mut super::policy::CurveCache::new(false))[slot];
    let ratio = (tail_log - base_log).exp();
    assert!((ratio - 1349.0).abs() < 1e-6, "expected 1349x ratio, got {ratio}");
}

/// Prefill launches `(capacity, consumed_tokens)` of one request on a lone lane with fixed launch
/// times in milliseconds.
fn prefill_launches(
    costs_ms: &[(usize, u64)],
    prompt: usize,
    boundaries: &[usize],
) -> Vec<(usize, usize)> {
    let max_cap = costs_ms.iter().map(|&(cap, _)| cap).max().unwrap();
    let capacities: Vec<_> = costs_ms.iter().map(|&(capacity, _)| capacity).collect();
    let mut s = prefill_catalog_engine(
        SchedulerLimits {
            max_active: 1,
            request_slots: 1,
            max_sequence_tokens: prompt.max(max_cap) + 256,
            prefill_chunk_size: max_cap,
            pages: 1024,
            snapshots: 64,
        },
        &capacities,
        &[],
        true,
        |cap| costs_ms.iter().find(|&&(c, _)| c == cap).unwrap().1 * MS,
        |_| MS,
    );
    s.configure_policy(PolicyConfig {
        output_token_value: 8.0,
        token_fairness: 0.0,
        delivery_fairness: 0.0,
        decode_age_price: 0.0,
        checkpoint_extra_work_fraction: 1.0,
        ..s.policy.clone()
    })
    .unwrap();
    let h = add(&mut s, 1, prompt, 16);
    s.request_mut(h).unwrap().message_boundaries = boundaries.to_vec();
    let mut launches = Vec::new();
    while (s.request(h).unwrap().consumed_tokens as usize) < prompt {
        let plan = step(&mut s, 0);
        if plan.kind == GraphKind::Prefill {
            launches.push((plan.token_capacity, plan.lanes[0].tokens));
        }
    }
    launches
}

const FIXED_COST_PREFILL_MS: [(usize, u64); 3] = [(128, 68), (256, 126), (512, 250)];

#[test]
fn prefill_tail_takes_one_padded_graph_when_two_launches_cost_more() {
    let costs = FIXED_COST_PREFILL_MS;
    assert_eq!(prefill_launches(&costs, 100, &[]), [(128, 100)]);
    // 128 + 128 costs 136 ms, one 256 launch costs 126 ms.
    assert_eq!(prefill_launches(&costs, 161, &[]), [(256, 161)]);
    // 256 + 128 + 128 costs 262 ms and 256 + 256 costs 252 ms, one 512 launch costs 250 ms.
    assert_eq!(prefill_launches(&costs, 411, &[]), [(512, 411)]);
}

#[test]
fn prefill_split_keeps_the_cheapest_sequence_and_its_most_efficient_launch_first() {
    let costs = FIXED_COST_PREFILL_MS;
    // 256 + 128 costs 194 ms, one 512 launch costs 250 ms.
    assert_eq!(prefill_launches(&costs, 300, &[]), [(256, 256), (128, 44)]);
    // 512 + 256 costs 376 ms, 512 + 128 + 128 costs 386 ms.
    assert_eq!(prefill_launches(&costs, 700, &[]), [(512, 512), (256, 188)]);
}

#[test]
fn prefill_sequence_is_planned_inside_each_message_segment() {
    let costs = FIXED_COST_PREFILL_MS;
    assert_eq!(prefill_launches(&costs, 300, &[161]), [(256, 161), (256, 139)]);
}

#[test]
fn long_prefill_keeps_the_graph_with_the_least_time_per_token() {
    let launches = prefill_launches(&FIXED_COST_PREFILL_MS, 4000, &[]);
    assert_eq!(launches.len(), 8);
    assert!(launches.iter().all(|(capacity, _)| *capacity == 512));
    assert_eq!(launches.iter().map(|(_, tokens)| tokens).sum::<usize>(), 4000);
}

#[test]
fn prefill_cheapest_cover_selects_full_large_chunks_across_single_and_multi_chunk_segments() {
    let costs = [
        (128, 169),
        (256, 333),
        (512, 498),
        (1024, 722),
        (2048, 1084),
        (2560, 1253),
        (3072, 1438),
        (3584, 1656),
        (4096, 1920),
    ];
    // 3584 has slightly higher single-launch tok/ms than 4096, but 4096 (1920 ms) beats
    // 3584 + 512 (2154 ms), and 4096 + 4096 (3840 ms) beats 3584 + 3584 + 1024 (4034 ms).
    assert_eq!(prefill_launches(&costs, 4096, &[]), [(4096, 4096)]);
    assert_eq!(prefill_launches(&costs, 8192, &[]), [(4096, 4096), (4096, 4096)]);
}

#[test]
fn prefill_sequence_rating_preserves_smaller_chunk_under_high_decode_age_price() {
    let mut s = prefill_catalog_engine(
        SchedulerLimits {
            max_active: 2,
            request_slots: 2,
            max_sequence_tokens: 4096,
            prefill_chunk_size: 512,
            pages: 512,
            snapshots: 32,
        },
        &[128, 256, 512],
        &[],
        true,
        |cap| FIXED_COST_PREFILL_MS.iter().find(|&&(c, _)| c == cap).unwrap().1 * MS,
        |_| MS,
    );
    set_cost(&mut s, GraphKind::Decode, 1, 1, 20 * MS);
    s.configure_policy(PolicyConfig {
        output_token_value: 8.0,
        token_fairness: 0.0,
        delivery_fairness: 0.0,
        decode_age_price: 0.25,
        coalescing_horizon_tokens: 0.0,
        ..s.policy.clone()
    })
    .unwrap();
    let dec = add(&mut s, 1, 64, 128);
    ready(&mut s, &[dec]);
    let pre = add(&mut s, 2, 161, 16);
    initialize(&mut s, pre);

    let (values, age_price, _) = s.lane_values(s.window_remaining().unwrap());
    assert!(age_price > 0.0);
    let mut candidates = Vec::new();
    s.candidates(&mut candidates, &values, age_price);
    let c128 = candidates
        .iter()
        .find(|c| c.kind == GraphKind::Prefill && c.capacity == 128)
        .unwrap();
    let c256 = candidates
        .iter()
        .find(|c| c.kind == GraphKind::Prefill && c.capacity == 256)
        .unwrap();
    // High decode_age_price makes 128 (68 ms blocking) outscore 256 (126 ms blocking) even after
    // sequence-rate capping because ValueRate::sequence charges age delay only for the launch.
    assert!(
        c128.rate.score > c256.rate.score,
        "128 ({:.4}) should still outscore 256 ({:.4}) under high decode age pressure",
        c128.rate.score,
        c256.rate.score
    );
}

#[test]
fn prefill_sequence_rating_respects_terminal_prefill_catalog_and_window() {
    for (term1024_ms, expected_first) in [
        // TerminalPrefill(1024) at 280 ms beats TerminalPrefill(512) (230 ms) + Prefill(128) (65 ms) = 295 ms.
        (280u64, (GraphKind::TerminalPrefill, 1024usize, 600usize)),
        // TerminalPrefill(1024) at 360 ms loses to TerminalPrefill(512) (230 ms) + Prefill(128) (65 ms) = 295 ms.
        (360u64, (GraphKind::TerminalPrefill, 512usize, 512usize)),
    ] {
        let mut s = prefill_catalog_engine(
            SchedulerLimits {
                max_active: 1,
                request_slots: 1,
                max_sequence_tokens: 4096,
                prefill_chunk_size: 1024,
                pages: 512,
                snapshots: 32,
            },
            &[64, 128, 256, 512, 1024],
            &[512, 1024],
            true,
            |cap| match cap {
                64 => 40 * MS,
                128 => 65 * MS,
                256 => 110 * MS,
                512 => 200 * MS,
                _ => 340 * MS,
            },
            |cap| if cap == 512 { 230 * MS } else { term1024_ms * MS },
        );
        s.configure_policy(PolicyConfig {
            output_token_value: 8.0,
            token_fairness: 0.0,
            delivery_fairness: 0.0,
            decode_age_price: 0.0,
            ..s.policy.clone()
        })
        .unwrap();

        let h = add(&mut s, 1, 600, 16);
        initialize(&mut s, h);
        let plan = s.plan().unwrap();
        assert_eq!(
            (plan.kind, plan.token_capacity, plan.lanes[0].tokens),
            expected_first,
            "term1024_ms={term1024_ms}"
        );
    }
}

#[test]
fn prefill_sequence_rating_respects_position_dependent_context_slope() {
    let mut s = prefill_catalog_engine(
        SchedulerLimits {
            max_active: 1,
            request_slots: 1,
            max_sequence_tokens: 16384,
            prefill_chunk_size: 512,
            pages: 2048,
            snapshots: 32,
        },
        &[128, 256, 512],
        &[],
        true,
        |cap| match cap {
            128 => 50 * MS,
            256 => 120 * MS,
            _ => 300 * MS,
        },
        |_| MS,
    );
    s.configure_policy(PolicyConfig {
        output_token_value: 8.0,
        token_fairness: 0.0,
        delivery_fairness: 0.0,
        decode_age_price: 0.0,
        checkpoint_extra_work_fraction: 1.0,
        ..s.policy.clone()
    })
    .unwrap();
    let observe_prefill = |s: &mut RequestScheduler, cap: usize, work: usize, start_position: u64, ns: u64| {
        let step = ScheduledStep {
            kind: GraphKind::Prefill,
            batch_capacity: 1,
            token_capacity: cap,
            draft_tokens: 0,
            packed_token_capacity: 0,
            lanes: vec![ScheduledLane {
                request: RequestHandle { slot: 0, generation: 1 },
                start_position,
                tokens: work,
            }],
            mixed: None,
            requires_feedback: false,
        };
        s.costs.observe(&step, gpu_time(ns));
    };
    s.advance_to(s.now_ns + s.policy.estimate_ttl_ns + 1).unwrap();
    // Train Prefill(128) with strong context slope and Prefill(256) with partial-fill savings plus
    // moderate context slope so at deep context (pos=8192) a single padded 256 launch beats
    // 128 + 128 on 161 remaining tokens.
    for _ in 0..3 {
        observe_prefill(&mut s, 128, 128, 0, 50 * MS);
        observe_prefill(&mut s, 128, 64, 0, 40 * MS);
        observe_prefill(&mut s, 128, 128, 8192, 110 * MS);
        observe_prefill(&mut s, 256, 256, 0, 120 * MS);
        observe_prefill(&mut s, 256, 128, 0, 90 * MS);
        observe_prefill(&mut s, 256, 256, 8192, 180 * MS);
        observe_prefill(&mut s, 512, 512, 0, 300 * MS);
        observe_prefill(&mut s, 512, 512, 8192, 420 * MS);
    }
    let h = add(&mut s, 1, 8192 + 161, 16);
    initialize(&mut s, h);
    {
        let r = s.request_mut(h).unwrap();
        r.consumed_tokens = 8192;
        r.scheduled_consumed = 8192;
    }
    let plan = s.plan().unwrap();
    assert_eq!(
        (plan.kind, plan.token_capacity, plan.lanes[0].tokens),
        (GraphKind::Prefill, 256, 161)
    );
}

#[test]
fn unmeasured_prefill_graphs_do_not_penalize_measured_first_launches() {
    let mut s = cold_engine(1, false);
    s.prefill_graphs(&[64, 128, 256, 512]).unwrap();
    set_cost(&mut s, GraphKind::Prefill, 1, 128, 215 * MS);
    let h = add(&mut s, 1, 4096, 128);
    s.request_mut(h).unwrap().message_boundaries = vec![200];
    assert_eq!(measured_step(&mut s, MS / 10, 0).kind, GraphKind::Init);
    let (values, age, _) = s.lane_values(s.window_remaining().unwrap());
    let mut candidates = Vec::new();
    s.candidates(&mut candidates, &values, age);
    let c128 = candidates
        .iter()
        .find(|c| c.kind == GraphKind::Prefill && c.capacity == 128)
        .expect("measured 128-token candidate must remain available");
    let expected_rate = ValueRate::new(
        215 * MS,
        s.lane_value_for_tokens_within(
            s.request(h).unwrap(),
            GraphKind::Prefill,
            1,
            128,
            0,
            215 * MS,
            values[h.slot as usize],
        ),
        age,
    );
    assert!((c128.rate.score - expected_rate.score).abs() < 1e-12);
}

#[test]
fn bulk_slot_cover_reuses_shared_tail_dp_across_candidate_capacities() {
    let mut s = cold_engine(1, false);
    s.prefill_graphs(&[64, 128, 256, 512]).unwrap();
    for (cap, ns) in [(64, 120 * MS), (128, 200 * MS), (256, 360 * MS), (512, 680 * MS)] {
        set_cost(&mut s, GraphKind::Prefill, 1, cap, ns);
    }
    let catalog = super::policy::PrefillCoverCatalog::build(&s, false).unwrap();
    // Exercise both a long segment well above 3 * max_capacity (512 * 3 = 1536) and a boundary
    // segment just above 3 * max_capacity where `start + work` lands inside `tail_dp`.
    for segment in [1536 + 64, 4096 + 161] {
        let exact_dp = catalog.solve_dp(0, segment, 0.0);
        let mut cache = super::policy::PrefillCoverCache::default();
        for work in [64, 128, 256, 512] {
            let (best_ns, rest_ns, has_terminal) = cache
                .cover_pair(&s, 0, false, 0, segment, false, work, false, 0.0)
                .expect("bulk cover should resolve");
            assert!(!has_terminal);
            assert_eq!(best_ns, exact_dp[0][0], "best_ns mismatch for segment={segment}");
            assert_eq!(
                rest_ns,
                exact_dp[work / super::policy::PREFILL_COVER_UNIT][0],
                "rest_ns mismatch for segment={segment}, work={work}"
            );
        }
        assert!(matches!(cache.slots[0], Some(super::policy::SlotCover::Bulk { .. })));
    }
}

#[test]
fn bulk_slot_cover_affine_stride_handles_segments_past_2048_chunks() {
    let mut s = cold_engine(1, false);
    s.prefill_graphs(&[64, 128, 256, 512]).unwrap();
    // Positive depth slope (`theta[2] > 0`) so `all_constant == false`, with 64 cheaper at
    // shallow depth and 128 cheaper after crossover (leaving 256/512 unmeasured so only 64/128
    // participate in the bulk cover).
    let observe = |s: &mut RequestScheduler, cap: usize, work: usize, start: usize, ns: u64| {
        let step = ScheduledStep {
            kind: GraphKind::Prefill,
            batch_capacity: 1,
            token_capacity: cap,
            draft_tokens: 0,
            packed_token_capacity: 0,
            lanes: vec![ScheduledLane {
                request: RequestHandle { slot: 0, generation: 1 },
                start_position: start as u64,
                tokens: work,
            }],
            mixed: None,
            requires_feedback: false,
        };
        s.costs.observe(&step, gpu_time(ns));
    };
    observe(&mut s, 64, 64, 0, 6_000);
    observe(&mut s, 64, 16, 0, 1_500);
    observe(&mut s, 64, 64, 65_536, 12_000);
    observe(&mut s, 128, 128, 0, 14_000);
    observe(&mut s, 128, 32, 0, 3_500);
    observe(&mut s, 128, 128, 65_536, 16_000);

    // 2500 chunks of 64 exceeds the prior 2048-step loop limit.
    let segment = 64 * 2500 + 32;
    let mut cache = super::policy::PrefillCoverCache::default();
    let (best_ns, rest_ns, has_terminal) = cache
        .cover_pair(&s, 0, false, 0, segment, false, 64, false, 0.0)
        .expect("affine bulk stride must resolve segments needing >2048 chunks");
    assert!(!has_terminal);
    assert!(rest_ns < best_ns && rest_ns > 0);
    assert!(matches!(cache.slots[0], Some(super::policy::SlotCover::Bulk { .. })));
}

#[test]
fn restored_deep_only_speculative_refresh_commits_and_skips_shallow_refresh() {
    use crate::execution::GraphDescriptor;
    let make_graphs = || {
        let mut graphs = super::tests::duration_graphs(4);
        graphs.retain(|g| g.kind != GraphKind::Speculative);
        graphs.push(GraphDescriptor {
            name: "spec-b4-w2".into(),
            kind: GraphKind::Speculative,
            sampling_mode: SamplingMode::General,
            confidence_width: 1,
            draft_tokens: 1,
            handle: 101,
            batch_capacity: 4,
            token_capacity: 2,
            packed_token_capacity: 8,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
            output_bindings: Vec::new(),
            grammar_delivery: false,
        });
        graphs.push(GraphDescriptor {
            name: "spec-b4-w4".into(),
            kind: GraphKind::Speculative,
            sampling_mode: SamplingMode::General,
            confidence_width: 3,
            draft_tokens: 3,
            handle: 102,
            batch_capacity: 4,
            token_capacity: 4,
            packed_token_capacity: 16,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
            output_bindings: Vec::new(),
            grammar_delivery: false,
        });
        graphs
    };
    let build = |graphs: &[GraphDescriptor]| {
        let mut s = RequestScheduler::new(
            [7; 32],
            SchedulerLimits {
                max_active: 4,
                request_slots: 4,
                max_sequence_tokens: 131_072,
                prefill_chunk_size: 4096,
                pages: 8192,
                snapshots: 64,
            },
            SchedulerCapabilities {
                completion_token_capacity: 4,
                vocabulary: 1024,
                page_tokens: 64,
                vision: crate::model::VisionCapabilities::disabled(),
                extra_features_per_image: 0,
                draft_pages_per_request: 0,
                completion_inputs: vec![],
                async_grammar_graphs: vec![],
                speculative_allocations: vec![],
                state_rows_per_request: None,
                core_parameters: vec![],
            },
        )
        .unwrap();
        s.graph_durations(graphs).unwrap();
        s.enable_speculation(&[1, 2, 4]).unwrap();
        s
    };

    let graphs = make_graphs();
    let mut records = super::cost::ActionCosts::prepared(&graphs, 4)
        .unwrap()
        .retained_durations();
    // Restore:
    // - spec-b4-w2 has BOTH shallow (10ms) and deep (12ms) priors.
    // - spec-b4-w4 has ONLY a deep prior (nanos = 0, spec_deep_nanos = Some(40ms)).
    // - Decode b4 has a 50ms prior so Speculative wins ordinary.
    for rec in &mut records {
        if rec.key == "Speculative:4:1:2:0:8" {
            rec.nanos = 10 * MS;
            rec.spec_deep_nanos = Some(12 * MS);
        } else if rec.key == "Speculative:4:3:4:0:16" {
            rec.nanos = 0;
            rec.spec_deep_nanos = Some(40 * MS);
        } else if rec.key.starts_with("Decode:4:") {
            rec.nanos = 50 * MS;
        }
    }

    // Case 1: Deep-context decoding (>= 64K) with refresh ready -> RefreshStart(spec-b4-w4) commits cleanly!
    let mut deep = build(&graphs);
    deep.costs.restore_durations(&records).unwrap();
    deep.advance_to(1_000).unwrap();
    let d0 = add(&mut deep, 1, 70_000, 128);
    {
        let r = deep.request_mut(d0).unwrap();
        r.phase = RequestPhase::Decode;
        r.consumed_tokens = 70_000;
        r.scheduled_consumed = 70_000;
        r.generated_tokens = 1;
        r.accounting.last_output_ns = Some(1_000);
    }
    let w2_step = ScheduledStep {
        draft_tokens: 1,
        kind: GraphKind::Speculative,
        batch_capacity: 4,
        token_capacity: 2,
        packed_token_capacity: 8,
        mixed: None,
        lanes: vec![ScheduledLane {
            request: d0,
            start_position: 70_000,
            tokens: 2,
        }],
        requires_feedback: false,
    };
    deep.costs.observe(&w2_step, gpu_time(12 * MS));
    deep.costs.observe(&w2_step, gpu_time(12 * MS));
    deep.refresh.credit_ns = super::refresh::CREDIT_CAP_NS;

    let plan = deep.plan().unwrap();
    let w4_key = super::cost::Key {
        drafts: 3,
        kind: GraphKind::Speculative,
        batch: 4,
        tokens: 4,
        prefill: 0,
        packed: 16,
    };
    assert_eq!(
        plan.origin,
        PlanOrigin::RefreshStart(w4_key),
        "deep-context refresh must select the restored deep-only speculative shape"
    );
    assert_eq!(plan.selected_cost.retained_ns, 40 * MS);
    deep.commit(&plan, Fence(1))
        .expect("committing RefreshStart for a restored deep-only speculative shape must not fail");

    // Case 2: Shallow-context decoding (< 64K) with refresh ready -> must NOT emit RefreshStart(w4_key)
    // because bin 0 is unmeasured (nanos == 0); Discovery handles shallow discovery instead.
    let mut shallow = build(&graphs);
    shallow.costs.restore_durations(&records).unwrap();
    shallow.advance_to(1_000).unwrap();
    let s0 = add(&mut shallow, 2, 1_024, 128);
    {
        let r = shallow.request_mut(s0).unwrap();
        r.phase = RequestPhase::Decode;
        r.consumed_tokens = 1_024;
        r.scheduled_consumed = 1_024;
        r.generated_tokens = 1;
        r.accounting.last_output_ns = Some(1_000);
    }
    let w2_shallow = ScheduledStep {
        draft_tokens: 1,
        kind: GraphKind::Speculative,
        batch_capacity: 4,
        token_capacity: 2,
        packed_token_capacity: 8,
        mixed: None,
        lanes: vec![ScheduledLane {
            request: s0,
            start_position: 1_024,
            tokens: 2,
        }],
        requires_feedback: false,
    };
    shallow.costs.observe(&w2_shallow, gpu_time(10 * MS));
    shallow.costs.observe(&w2_shallow, gpu_time(10 * MS));
    shallow.refresh.credit_ns = super::refresh::CREDIT_CAP_NS;

    let shallow_plan = shallow.plan().unwrap();
    assert_ne!(
        shallow_plan.origin,
        PlanOrigin::RefreshStart(w4_key),
        "shallow decoding must never emit RefreshStart for an unmeasured shallow bin"
    );
    shallow
        .commit(&shallow_plan, Fence(1))
        .expect("shallow plan must commit cleanly");
}

#[test]
fn coalescing_prefill_log_bonus_matches_reference_and_bounds_powered_evaluations() {
    use crate::execution::GraphDescriptor;
    let mut graphs = super::tests::duration_graphs(8);
    graphs.retain(|g| g.kind != GraphKind::Speculative);
    for (batch, drafts, width, packed) in [
        (1usize, 3usize, 4usize, 4usize),
        (4, 3, 4, 12),
        (8, 3, 4, 24),
        (8, 5, 6, 36),
    ] {
        graphs.push(GraphDescriptor {
            name: format!("spec-b{batch}-w{width}-p{packed}"),
            kind: GraphKind::Speculative,
            sampling_mode: SamplingMode::General,
            confidence_width: drafts,
            draft_tokens: drafts,
            handle: batch * 100 + packed,
            batch_capacity: batch,
            token_capacity: width,
            packed_token_capacity: packed,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
            output_bindings: Vec::new(),
            grammar_delivery: false,
        });
    }
    let mut policy = PolicyConfig::default();
    policy.adaptive_verification_alpha = 0.7;
    policy.adaptive_verification_alpha_by_batch = vec![(4, 0.85), (8, 0.55)];
    let mut s = RequestScheduler::new(
        [8; 32],
        SchedulerLimits {
            max_active: 8,
            request_slots: 8,
            max_sequence_tokens: 4096,
            prefill_chunk_size: 512,
            pages: 1024,
            snapshots: 64,
        },
        SchedulerCapabilities {
            completion_token_capacity: 6,
            vocabulary: 1024,
            page_tokens: 64,
            vision: crate::model::VisionCapabilities::disabled(),
            extra_features_per_image: 0,
            draft_pages_per_request: 0,
            completion_inputs: vec![],
            async_grammar_graphs: vec![],
            speculative_allocations: vec![],
            state_rows_per_request: None,
            core_parameters: vec![],
        },
    )
    .unwrap();
    s.policy = policy;
    s.graph_durations(&graphs).unwrap();
    s.enable_speculation(&[1, 4, 6]).unwrap();
    for (batch, drafts, width, packed, dur_ms) in [
        (1usize, 3usize, 4usize, 4usize, 4u64),
        (4, 3, 4, 12, 5),
        (8, 3, 4, 24, 6),
        (8, 5, 6, 36, 7),
    ] {
        s.costs.set_measured(
            &ScheduledStep {
                draft_tokens: drafts,
                kind: GraphKind::Speculative,
                batch_capacity: batch,
                token_capacity: width,
                packed_token_capacity: packed,
                mixed: None,
                lanes: vec![],
                requires_feedback: false,
            },
            dur_ms * MS,
        );
    }

    let decoders: Vec<_> = (0..3).map(|id| add(&mut s, id, 64, 64 + id as u32 * 8)).collect();
    ready(&mut s, &decoders);
    let prefillers: Vec<_> = (10..14).map(|id| add(&mut s, id, 512, 64)).collect();
    for &p in &prefillers {
        initialize(&mut s, p);
    }

    // Measure powered curve evaluations during a full select_plan() (which shares CurveCache across
    // lane_values + candidates) and verify the coalescing bonus matches a direct reference calculation.
    super::rounds::CURVE_EVALUATIONS.set(0);
    super::rounds::POWERED_CURVE_EVALUATIONS.set(0);
    let mut cache = super::policy::CurveCache::new(false);
    let bonus = s.coalescing_prefill_log_bonus(&mut cache);
    let powered_evals = super::rounds::POWERED_CURVE_EVALUATIONS.get();
    let curve_evals = super::rounds::CURVE_EVALUATIONS.get();
    // 3 decoders x 3 distinct alphas (0.7 default, 0.85, 0.55) = at most 9 powered curve evaluations!
    assert_eq!(curve_evals, decoders.len());
    assert!(
        powered_evals <= decoders.len() * 3,
        "expected O(D * A) powered evaluations, got {powered_evals}"
    );
    for &p in &prefillers {
        let val = bonus[p.slot as usize];
        assert!(val.is_finite(), "prefiller must receive a finite coalescing bonus");
    }

    // Reference check: recompute expected_at directly without prefix precomputation.
    let raw_curves: Vec<Vec<f64>> = decoders
        .iter()
        .map(|&h| s.speculative_curve(s.request(h).unwrap(), false))
        .collect();
    let rems: Vec<usize> = decoders
        .iter()
        .map(|&h| {
            let r = s.request(h).unwrap();
            (r.max_new_tokens - r.generated_tokens) as usize
        })
        .collect();
    let ref_expected = |batch: usize, eff_width: f64| -> f64 {
        let alpha = s.policy.alpha_for_batch(batch);
        let drafts = eff_width - 1.0;
        let full = (drafts.floor() as usize).min(5);
        let frac = (drafts - full as f64).clamp(0.0, 1.0);
        let mut sum = 0.0;
        for c in &raw_curves {
            for &p in &c[..full.min(c.len())] {
                sum += p.powf(alpha);
            }
            if full < c.len() && frac > 0.0 {
                sum += frac * c[full].powf(alpha);
            }
        }
        1.0 + sum / raw_curves.len() as f64
    };
    let ref_rate = |n: usize| -> f64 {
        let mut best = 0.0f64;
        for shape in s.costs.packed_round_shapes_for_bin(0) {
            if shape.nanos == 0 {
                continue;
            }
            let served = n.min(shape.batch);
            let max_per_lane = (shape.drafts + 1).min(shape.width) as f64;
            let eff_width = max_per_lane.min(shape.tokens as f64 / served as f64).max(1.0);
            let mean_out = rems
                .iter()
                .map(|&rem| ref_expected(shape.batch, eff_width).min(rem as f64).max(1.0))
                .sum::<f64>()
                / rems.len() as f64;
            best = best.max(served as f64 * mean_out / (shape.nanos as f64 / 1e6));
        }
        best
    };
    let base = ref_rate(decoders.len());
    let mut best_surplus = 0.0f64;
    for added in 1..=prefillers.len() {
        let next = ref_rate(decoders.len() + added);
        if next > base {
            let mult = ((decoders.len() + added) as f64 / added as f64) * (1.0 - base / next);
            best_surplus = best_surplus.max(s.policy.output_token_value * mult);
        }
    }
    for &p in &prefillers {
        let r = s.request(p).unwrap();
        let ph = s.policy.coalescing_horizon_tokens.min((r.max_new_tokens as usize - 1) as f64);
        let horizon = rems.iter().map(|&rem| (rem as f64).min(ph)).sum::<f64>() / rems.len() as f64;
        let expected_log = ((best_surplus * horizon) / r.initial_prefill_tokens() as f64).ln();
        assert!(
            (bonus[p.slot as usize] - expected_log).abs() < 1e-12,
            "bonus mismatch: got {} vs ref {}",
            bonus[p.slot as usize],
            expected_log
        );
    }
}

#[test]
fn mixed_shallow_and_deep_speculative_cohorts_price_each_bin_consistently_and_allow_bin_refresh() {
    use crate::execution::GraphDescriptor;
    let spec = |name: &str, batch, drafts, width| GraphDescriptor {
        name: name.into(),
        kind: GraphKind::Speculative,
        sampling_mode: SamplingMode::General,
        confidence_width: drafts,
        draft_tokens: drafts,
        handle: batch * 100 + width,
        batch_capacity: batch,
        token_capacity: width,
        packed_token_capacity: batch * width,
        prefill_capacity: 0,
        estimated_duration_ns: 0,
        input_bindings: vec![],
        tuned_bindings: vec![],
        output_bindings: Vec::new(),
        grammar_delivery: false,
    };
    let build = |graphs: &[GraphDescriptor]| {
        let mut s = RequestScheduler::new(
            [11; 32],
            SchedulerLimits {
                max_active: 4,
                request_slots: 4,
                max_sequence_tokens: 131_072,
                prefill_chunk_size: 4096,
                pages: 8192,
                snapshots: 64,
            },
            SchedulerCapabilities {
                completion_token_capacity: 4,
                vocabulary: 1024,
                page_tokens: 64,
                vision: crate::model::VisionCapabilities::disabled(),
                extra_features_per_image: 0,
                draft_pages_per_request: 0,
                completion_inputs: vec![],
                async_grammar_graphs: vec![],
                speculative_allocations: vec![],
                state_rows_per_request: None,
                core_parameters: vec![],
            },
        )
        .unwrap();
        s.graph_durations(graphs).unwrap();
        s.enable_speculation(&[1, 2, 4]).unwrap();
        s
    };
    let mut graphs = super::tests::duration_graphs(4);
    graphs.retain(|g| g.kind != GraphKind::Speculative);
    graphs.push(spec("spec-b1-w2", 1, 1, 2));
    graphs.push(spec("spec-b1-w4", 1, 3, 4));
    graphs.push(spec("spec-b4-w2", 4, 1, 2));
    graphs.push(spec("spec-b4-w4", 4, 3, 4));

    let make_step = |batch, drafts, width, req, pos| ScheduledStep {
        draft_tokens: drafts,
        kind: GraphKind::Speculative,
        batch_capacity: batch,
        token_capacity: width,
        packed_token_capacity: batch * width,
        mixed: None,
        lanes: vec![ScheduledLane {
            request: req,
            start_position: pos,
            tokens: width,
        }],
        requires_feedback: false,
    };
    let set_decode = |s: &mut RequestScheduler, handle: RequestHandle, pos: u64, now_ns: u64| {
        let r = s.request_mut(handle).unwrap();
        r.phase = RequestPhase::Decode;
        r.consumed_tokens = pos;
        r.scheduled_consumed = pos;
        r.generated_tokens = 1;
        r.accounting.last_output_ns = Some(now_ns);
    };

    // Case 1: Both bins measured (bin 0 = 6ms, bin 1 = 15ms) with mixed <64K and >=64K decoders.
    // A purely-shallow subset cohort must be priced at 6ms (never poisoned by 15ms) and emit
    // matching `plan.estimated_duration_ns == plan.selected_cost.retained_ns == 6ms`.
    let mut s = build(&graphs);
    s.advance_to(10 * MS).unwrap();
    let shallow_req = add(&mut s, 1, 1_024, 128);
    let deep_req = add(&mut s, 2, 80_000, 128);
    set_decode(&mut s, shallow_req, 1_024, 10 * MS);
    set_decode(&mut s, deep_req, 80_000, 10 * MS);
    for (batch, drafts, width, bin0_ms, bin1_ms) in [
        (1, 1, 2, 6, 15),
        (1, 3, 4, 9, 25),
        (4, 1, 2, 14, 30),
        (4, 3, 4, 18, 40),
    ] {
        let st0 = make_step(batch, drafts, width, shallow_req, 1_024);
        let st1 = make_step(batch, drafts, width, deep_req, 80_000);
        s.costs.observe(&st0, gpu_time(bin0_ms * MS));
        s.costs.observe(&st0, gpu_time(bin0_ms * MS));
        s.costs.observe(&st1, gpu_time(bin1_ms * MS));
        s.costs.observe(&st1, gpu_time(bin1_ms * MS));
    }
    let plan = s.plan().unwrap();
    assert_eq!(plan.step.kind, GraphKind::Speculative);
    assert_eq!(plan.step.lanes.len(), 1);
    assert_eq!(plan.step.lanes[0].request, shallow_req);
    assert_eq!(plan.estimated_duration_ns, 6 * MS);
    assert_eq!(plan.selected_cost.retained_ns, 6 * MS);
    assert_eq!(plan.selected_cost.freshness, CostFreshness::Fresh);
    s.commit(&plan, Fence(1)).unwrap();

    // Case 2: Deep-only measured (bin 0 = 0, bin 1 = 15ms) with mixed <64K and >=64K decoders.
    // A purely-shallow subset cohort must keep 0-ns Discovery priority with matching
    // `estimated_duration_ns == 0 == selected_cost.retained_ns`, and acceptance_probe must NOT
    // pick an unmeasured shallow cohort.
    let mut disc = build(&graphs);
    disc.advance_to(10 * MS).unwrap();
    let s_req = add(&mut disc, 3, 1_024, 128);
    let d_req = add(&mut disc, 4, 80_000, 128);
    set_decode(&mut disc, s_req, 1_024, 10 * MS);
    set_decode(&mut disc, d_req, 80_000, 10 * MS);
    for (batch, drafts, width, bin1_ms) in [(1, 1, 2, 15), (1, 3, 4, 25), (4, 1, 2, 18), (4, 3, 4, 30)] {
        let st1 = make_step(batch, drafts, width, d_req, 80_000);
        disc.costs.observe(&st1, gpu_time(bin1_ms * MS));
        disc.costs.observe(&st1, gpu_time(bin1_ms * MS));
    }
    let disc_plan = disc.plan().unwrap();
    assert_eq!(disc_plan.origin, PlanOrigin::Discovery);
    assert_eq!(disc_plan.step.kind, GraphKind::Speculative);
    assert!(
        disc_plan.step.lanes.iter().all(|lane| lane.start_position < 65_536),
        "discovery plan must be purely shallow when bin 1 is measured and bin 0 is unmeasured"
    );
    assert_eq!(disc_plan.estimated_duration_ns, 0);
    assert_eq!(disc_plan.selected_cost.retained_ns, 0);
    assert_eq!(disc_plan.selected_cost.freshness, CostFreshness::Unknown);
    disc.commit(&disc_plan, Fence(1)).unwrap();

    // Case 3: Shallow-only cohort refresh works alongside deep slots when bin 0 is stale and bin 1 is fresh.
    let mut ref_sched = build(&graphs);
    ref_sched.advance_to(1_000).unwrap();
    let rs = add(&mut ref_sched, 5, 1_024, 128);
    let rd = add(&mut ref_sched, 6, 80_000, 128);
    set_decode(&mut ref_sched, rs, 1_024, 1_000);
    set_decode(&mut ref_sched, rd, 80_000, 1_000);
    // Measure bin 0 at t=1_000ns, then advance past 30s TTL and refresh bin 1 + b1-w2 bin 0,
    // leaving b1-w4 stale ONLY in bin 0 (fresh in bin 1!).
    for (batch, drafts, width, bin0_ms) in [(1, 1, 2, 6), (1, 3, 4, 12), (4, 1, 2, 20), (4, 3, 4, 35)] {
        let st0 = make_step(batch, drafts, width, rs, 1_024);
        ref_sched.costs.observe(&st0, gpu_time(bin0_ms * MS));
        ref_sched.costs.observe(&st0, gpu_time(bin0_ms * MS));
    }
    ref_sched.advance_to(35_000 * MS).unwrap();
    set_decode(&mut ref_sched, rs, 1_024, 35_000 * MS);
    set_decode(&mut ref_sched, rd, 80_000, 35_000 * MS);
    // Fresh bin 1 for ALL shapes, fresh bin 0 for all shapes EXCEPT b1-w4 (stays stale in bin 0).
    for (batch, drafts, width, bin1_ms) in [(1, 1, 2, 15), (1, 3, 4, 25), (4, 1, 2, 22), (4, 3, 4, 36)] {
        let st1 = make_step(batch, drafts, width, rd, 80_000);
        ref_sched.costs.observe(&st1, gpu_time(bin1_ms * MS));
        ref_sched.costs.observe(&st1, gpu_time(bin1_ms * MS));
    }
    for (batch, drafts, width, bin0_ms) in [(1, 1, 2, 6), (4, 1, 2, 20), (4, 3, 4, 35)] {
        let st0 = make_step(batch, drafts, width, rs, 1_024);
        ref_sched.costs.observe(&st0, gpu_time(bin0_ms * MS));
        ref_sched.costs.observe(&st0, gpu_time(bin0_ms * MS));
    }
    ref_sched.refresh.credit_ns = super::refresh::CREDIT_CAP_NS;
    let b1_w4_key = super::cost::Key {
        drafts: 3,
        kind: GraphKind::Speculative,
        batch: 1,
        tokens: 4,
        prefill: 0,
        packed: 4,
    };
    let ref_plan = ref_sched.plan().unwrap();
    assert_eq!(ref_plan.origin, PlanOrigin::RefreshStart(b1_w4_key));
    assert_eq!(ref_plan.step.lanes.len(), 1);
    assert_eq!(ref_plan.step.lanes[0].request, rs);
    assert_eq!(ref_plan.estimated_duration_ns, 12 * MS);
    assert_eq!(ref_plan.selected_cost.retained_ns, 12 * MS);
    assert_eq!(ref_plan.selected_cost.freshness, CostFreshness::Stale);
    ref_sched.commit(&ref_plan, Fence(1)).unwrap();

    // Case 4: Never-measured deep bin (bin 0 fresh, bin 1 == 0) keeps 2-frame pipelining on
    // ordinary deep rounds (Stale, observed_at_ns = None, requires_feedback = false) and enables
    // funded RefreshStart for remaining unmeasured deep shapes.
    let mut deep_ref = build(&graphs);
    deep_ref.advance_to(5 * MS).unwrap();
    let d_only = add(&mut deep_ref, 7, 80_000, 128);
    set_decode(&mut deep_ref, d_only, 80_000, 5 * MS);
    for (batch, drafts, width, bin0_ms) in [(1, 1, 2, 6), (1, 3, 4, 12), (4, 1, 2, 18), (4, 3, 4, 30)] {
        let st0 = make_step(batch, drafts, width, d_only, 1_024);
        deep_ref.costs.observe(&st0, gpu_time(bin0_ms * MS));
        deep_ref.costs.observe(&st0, gpu_time(bin0_ms * MS));
    }
    let ord_deep = deep_ref.plan().unwrap();
    assert_eq!(ord_deep.origin, PlanOrigin::Ordinary);
    assert_eq!(ord_deep.selected_cost.freshness, CostFreshness::Stale);
    assert_eq!(ord_deep.selected_cost.observed_at_ns, None);
    assert!(
        !ord_deep.step.requires_feedback,
        "shallow-fallback deep round must keep 2-frame pipelining"
    );
    // With refresh credit ready, funded refresh targets another unmeasured bin-1 shape and commits cleanly.
    deep_ref.refresh.credit_ns = super::refresh::CREDIT_CAP_NS;
    let refresh_deep = deep_ref.plan().unwrap();
    assert!(
        matches!(refresh_deep.origin, PlanOrigin::RefreshStart(_)),
        "expected funded RefreshStart for unmeasured deep bin, got {:?}",
        refresh_deep.origin
    );
    assert_eq!(refresh_deep.selected_cost.freshness, CostFreshness::Stale);
    assert_eq!(refresh_deep.selected_cost.observed_at_ns, None);
    assert!(!refresh_deep.step.requires_feedback);
    deep_ref.commit(&refresh_deep, Fence(1)).unwrap();

    // Case 5: Fixed-width mixed <64K + >=64K cohorts also price bin 0 and bin 1 separately.
    let mut fixed = build(&graphs);
    fixed.speculative_fixed_width = Some(2);
    fixed.advance_to(10 * MS).unwrap();
    let fs = add(&mut fixed, 8, 1_024, 128);
    let fd = add(&mut fixed, 9, 80_000, 128);
    set_decode(&mut fixed, fs, 1_024, 10 * MS);
    set_decode(&mut fixed, fd, 80_000, 10 * MS);
    for (batch, drafts, width, bin0_ms, bin1_ms) in [
        (1, 1, 2, 6, 15),
        (1, 3, 4, 9, 25),
        (4, 1, 2, 14, 30),
        (4, 3, 4, 18, 40),
    ] {
        let st0 = make_step(batch, drafts, width, fs, 1_024);
        let st1 = make_step(batch, drafts, width, fd, 80_000);
        fixed.costs.observe(&st0, gpu_time(bin0_ms * MS));
        fixed.costs.observe(&st0, gpu_time(bin0_ms * MS));
        fixed.costs.observe(&st1, gpu_time(bin1_ms * MS));
        fixed.costs.observe(&st1, gpu_time(bin1_ms * MS));
    }
    let fixed_plan = fixed.plan().unwrap();
    assert_eq!(fixed_plan.step.kind, GraphKind::Speculative);
    assert_eq!(fixed_plan.estimated_duration_ns, fixed_plan.selected_cost.retained_ns);
    assert_eq!(fixed_plan.step.lanes.len(), 1);
    assert_eq!(fixed_plan.step.lanes[0].request, fs);
    assert_eq!(fixed_plan.estimated_duration_ns, 6 * MS);

    // Case 6: `add_candidate` for `GraphKind::Speculative` with mixed <64K + >=64K slots emits
    // both shallow-only (bin 0) and deep-inclusive (bin 1) candidates with matching durations.
    let mut direct_out = Vec::new();
    let mut direct_curves = super::policy::CurveCache::new(false);
    let (direct_values, direct_age, _) = fixed.lane_values(0);
    let mixed_mask = (1u64 << fs.slot) | (1u64 << fd.slot);
    fixed.add_candidate(
        &mut direct_out,
        GraphKind::Speculative,
        1,
        2,
        mixed_mask,
        &direct_values,
        direct_age,
        super::cost::PrefillDiscoveryAvailability::default(),
        &mut direct_curves,
    );
    assert_eq!(direct_out.len(), 2);
    let shallow_cand = direct_out
        .iter()
        .find(|c| fixed.active_spec_bin_for_mask(c.mask) == 0)
        .expect("mixed add_candidate must emit shallow-only bin-0 candidate");
    let deep_cand = direct_out
        .iter()
        .find(|c| fixed.active_spec_bin_for_mask(c.mask) == 1)
        .expect("mixed add_candidate must emit deep-inclusive bin-1 candidate");
    assert_eq!(shallow_cand.mask, 1u64 << fs.slot);
    assert_eq!(shallow_cand.duration_ns, 6 * MS);
    assert_eq!(deep_cand.mask, 1u64 << fd.slot);
    assert_eq!(deep_cand.duration_ns, 15 * MS);
}

#[test]
fn surplus_history_table_supports_draft_depths_at_and_above_sixteen() {
    let depth = 24usize;
    let mut forecasts = rounds::Forecasts::new(depth + 1);
    let flat_forecast = vec![0.5f32; depth];
    // Push bursty 24-depth curves (half all-1.0, half all-0.0) so order-statistic concentration
    // exceeds 1.0 well past depth 15 (at quota = 20 < 24, factor must be > 1.0, whereas old
    // depth-15 truncation returned 1.0 for any draft_budget >= lanes * 15).
    for i in 0..8 {
        let actual = if i % 2 == 0 {
            vec![1.0f32; depth]
        } else {
            vec![0.0f32; depth]
        };
        forecasts.observe_surplus(actual, flat_forecast.clone());
    }
    let table = forecasts
        .surplus_table(depth)
        .expect("24-depth surplus table must be built without depth-15 truncation");
    let factor_at_20 = table.factor(2, 2 * 20, 1.0);
    assert!(
        factor_at_20 > 1.05,
        "expected surplus factor > 1.05 at quota 20/24 (untruncated), got {factor_at_20}"
    );
    let factor_at_full = table.factor(2, 2 * depth, 1.0);
    assert!(
        (factor_at_full - 1.0).abs() < 1e-9,
        "expected surplus factor == 1.0 at full quota 24/24, got {factor_at_full}"
    );
}

#[test]
fn speculative_refresh_probes_opposite_bin_of_winning_ordinary_shape() {
    use crate::execution::GraphDescriptor;
    let spec = |name: &str, batch, drafts, width| GraphDescriptor {
        name: name.into(),
        kind: GraphKind::Speculative,
        sampling_mode: SamplingMode::General,
        confidence_width: drafts,
        draft_tokens: drafts,
        handle: batch * 100 + width,
        batch_capacity: batch,
        token_capacity: width,
        packed_token_capacity: batch * width,
        prefill_capacity: 0,
        estimated_duration_ns: 0,
        input_bindings: vec![],
        tuned_bindings: vec![],
        output_bindings: Vec::new(),
        grammar_delivery: false,
    };
    let build = |graphs: &[GraphDescriptor]| {
        let mut s = RequestScheduler::new(
            [12; 32],
            SchedulerLimits {
                max_active: 4,
                request_slots: 4,
                max_sequence_tokens: 131_072,
                prefill_chunk_size: 4096,
                pages: 8192,
                snapshots: 64,
            },
            SchedulerCapabilities {
                completion_token_capacity: 4,
                vocabulary: 1024,
                page_tokens: 64,
                vision: crate::model::VisionCapabilities::disabled(),
                extra_features_per_image: 0,
                draft_pages_per_request: 0,
                completion_inputs: vec![],
                async_grammar_graphs: vec![],
                speculative_allocations: vec![],
                state_rows_per_request: None,
                core_parameters: vec![],
            },
        )
        .unwrap();
        s.graph_durations(graphs).unwrap();
        s.enable_speculation(&[1, 2, 4]).unwrap();
        s
    };
    let mut graphs = super::tests::duration_graphs(4);
    graphs.retain(|g| g.kind != GraphKind::Speculative);
    graphs.push(spec("spec-b1-w2", 1, 1, 2));
    graphs.push(spec("spec-b1-w4", 1, 3, 4));
    graphs.push(spec("spec-b4-w2", 4, 1, 2));
    graphs.push(spec("spec-b4-w4", 4, 3, 4));

    let make_step = |batch, drafts, width, req, pos| ScheduledStep {
        draft_tokens: drafts,
        kind: GraphKind::Speculative,
        batch_capacity: batch,
        token_capacity: width,
        packed_token_capacity: batch * width,
        mixed: None,
        lanes: vec![ScheduledLane {
            request: req,
            start_position: pos,
            tokens: width,
        }],
        requires_feedback: false,
    };
    let set_decode = |s: &mut RequestScheduler, handle: RequestHandle, pos: u64, now_ns: u64| {
        let r = s.request_mut(handle).unwrap();
        r.phase = RequestPhase::Decode;
        r.consumed_tokens = pos;
        r.scheduled_consumed = pos;
        r.generated_tokens = 1;
        r.accounting.last_output_ns = Some(now_ns);
    };

    let b1_w2_key = super::cost::Key {
        drafts: 1,
        kind: GraphKind::Speculative,
        batch: 1,
        tokens: 2,
        prefill: 0,
        packed: 2,
    };

    // Case A: Winning shallow ordinary shape (`b1-w2` in bin 0) is the SOLE shape unmeasured in bin 1.
    // All other speculative shapes are fresh in BOTH bin 0 and bin 1.
    let mut s = build(&graphs);
    s.advance_to(10 * MS).unwrap();
    let shallow_req = add(&mut s, 1, 1_024, 128);
    let deep_req = add(&mut s, 2, 80_000, 128);
    set_decode(&mut s, shallow_req, 1_024, 10 * MS);
    set_decode(&mut s, deep_req, 80_000, 10 * MS);
    // Fresh bin 0 for all shapes (`b1-w2` = 6 ms wins shallow ordinary).
    for (batch, drafts, width, bin0_ms) in [(1, 1, 2, 6), (1, 3, 4, 14), (4, 1, 2, 20), (4, 3, 4, 35)] {
        let st0 = make_step(batch, drafts, width, shallow_req, 1_024);
        s.costs.observe(&st0, gpu_time(bin0_ms * MS));
        s.costs.observe(&st0, gpu_time(bin0_ms * MS));
    }
    // Fresh bin 1 for all shapes EXCEPT `b1-w2`, which stays unmeasured in bin 1 (shallow fallback 6 ms, Stale).
    for (batch, drafts, width, bin1_ms) in [(1, 3, 4, 25), (4, 1, 2, 30), (4, 3, 4, 40)] {
        let st1 = make_step(batch, drafts, width, deep_req, 80_000);
        s.costs.observe(&st1, gpu_time(bin1_ms * MS));
        s.costs.observe(&st1, gpu_time(bin1_ms * MS));
    }
    // Make sure shallow `b1-w2` strictly beats deep `b1-w2` as ordinary (e.g. shallow has higher age
    // or wait: give `b1-w2` a stale expired bin-1 cost or confirm ordinary picks shallow first!).
    // With unmeasured bin 1, shallow fallback for `b1-w2` is 6 ms; let `shallow_req` have slightly
    // earlier `last_output_ns` so shallow `b1-w2` unambiguously wins `ordinary` in bin 0.
    s.request_mut(shallow_req).unwrap().accounting.last_output_ns = Some(5 * MS);
    let ord = s.plan().unwrap();
    assert_eq!(ord.origin, PlanOrigin::Ordinary);
    assert_eq!(super::cost::Key::from_step(&ord.step), b1_w2_key);
    assert!(
        ord.step.lanes.iter().all(|lane| lane.start_position < 65_536),
        "ordinary winner must be in shallow bin 0"
    );

    // Fund refresh credit: RefreshStart must NOT drop `b1_w2_key` across all bins; it must probe
    // `b1_w2_key` in bin 1 (with `deep_req`) and commit cleanly.
    s.refresh.credit_ns = super::refresh::CREDIT_CAP_NS;
    let refresh_plan = s.plan().unwrap();
    assert_eq!(refresh_plan.origin, PlanOrigin::RefreshStart(b1_w2_key));
    assert_eq!(super::cost::Key::from_step(&refresh_plan.step), b1_w2_key);
    assert!(
        refresh_plan.step.lanes.iter().any(|lane| lane.start_position >= 65_536),
        "RefreshStart must probe b1-w2 in deep bin 1, got lanes {:?}",
        refresh_plan.step.lanes
    );
    assert_eq!(refresh_plan.selected_cost.freshness, CostFreshness::Stale);
    s.commit(&refresh_plan, Fence(1))
        .expect("committing opposite-bin RefreshStart on winning ordinary shape must succeed");

    // Case B (symmetric): Winning deep ordinary shape (`b1-w2` in bin 1) is the SOLE shape stale in bin 0.
    let mut sym = build(&graphs);
    sym.advance_to(1_000).unwrap();
    let rs = add(&mut sym, 3, 1_024, 128);
    let rd = add(&mut sym, 4, 80_000, 128);
    set_decode(&mut sym, rs, 1_024, 1_000);
    set_decode(&mut sym, rd, 80_000, 1_000);
    // Measure bin 0 for all shapes at t=1_000 ns, then advance past 30 s TTL.
    for (batch, drafts, width, bin0_ms) in [(1, 1, 2, 18), (1, 3, 4, 24), (4, 1, 2, 28), (4, 3, 4, 40)] {
        let st0 = make_step(batch, drafts, width, rs, 1_024);
        sym.costs.observe(&st0, gpu_time(bin0_ms * MS));
        sym.costs.observe(&st0, gpu_time(bin0_ms * MS));
    }
    sym.advance_to(35_000 * MS).unwrap();
    set_decode(&mut sym, rs, 1_024, 35_000 * MS);
    set_decode(&mut sym, rd, 80_000, 35_000 * MS);
    // Refresh bin 1 for ALL shapes (with `b1-w2` fastest at 6 ms so deep `b1-w2` wins ordinary),
    // and refresh bin 0 for all shapes EXCEPT `b1-w2` (which remains stale in bin 0 at 18 ms).
    for (batch, drafts, width, bin1_ms) in [(1, 1, 2, 6), (1, 3, 4, 20), (4, 1, 2, 26), (4, 3, 4, 38)] {
        let st1 = make_step(batch, drafts, width, rd, 80_000);
        sym.costs.observe(&st1, gpu_time(bin1_ms * MS));
        sym.costs.observe(&st1, gpu_time(bin1_ms * MS));
    }
    for (batch, drafts, width, bin0_ms) in [(1, 3, 4, 24), (4, 1, 2, 28), (4, 3, 4, 40)] {
        let st0 = make_step(batch, drafts, width, rs, 1_024);
        sym.costs.observe(&st0, gpu_time(bin0_ms * MS));
        sym.costs.observe(&st0, gpu_time(bin0_ms * MS));
    }
    let ord_deep = sym.plan().unwrap();
    assert_eq!(ord_deep.origin, PlanOrigin::Ordinary);
    assert_eq!(super::cost::Key::from_step(&ord_deep.step), b1_w2_key);
    assert!(
        ord_deep.step.lanes.iter().any(|lane| lane.start_position >= 65_536),
        "ordinary winner must be in deep bin 1"
    );

    sym.refresh.credit_ns = super::refresh::CREDIT_CAP_NS;
    let refresh_shallow = sym.plan().unwrap();
    assert_eq!(refresh_shallow.origin, PlanOrigin::RefreshStart(b1_w2_key));
    assert_eq!(super::cost::Key::from_step(&refresh_shallow.step), b1_w2_key);
    assert!(
        refresh_shallow.step.lanes.iter().all(|lane| lane.start_position < 65_536),
        "RefreshStart must probe b1-w2 in shallow bin 0, got lanes {:?}",
        refresh_shallow.step.lanes
    );
    assert_eq!(refresh_shallow.selected_cost.freshness, CostFreshness::Stale);
    sym.commit(&refresh_shallow, Fence(1))
        .expect("committing shallow opposite-bin RefreshStart on deep ordinary winner must succeed");
}

#[test]
fn ttft_max_chunk_survives_resize_prefill_on_refused_interior_cut() {
    use crate::execution::GraphDescriptor;

    let build = |with_mixed: bool, policy: PolicyConfig| {
        let caps = [512usize, 1024, 2048, 4096, 8192];
        let mut s = RequestScheduler::new(
            [7; 32],
            SchedulerLimits {
                max_active: 4,
                request_slots: 4,
                max_sequence_tokens: 32_768,
                prefill_chunk_size: 8_192,
                pages: 4_096,
                snapshots: 2,
            },
            SchedulerCapabilities {
                completion_token_capacity: 1,
                vocabulary: 1024,
                page_tokens: 128,
                vision: crate::model::VisionCapabilities::disabled(),
                extra_features_per_image: 0,
                draft_pages_per_request: 0,
                completion_inputs: vec![],
                async_grammar_graphs: vec![],
                speculative_allocations: vec![],
                state_rows_per_request: None,
                core_parameters: vec![],
            },
        )
        .unwrap();
        s.policy = policy;
        s.prefill_graphs(&caps).unwrap();
        s.terminal_prefill_graphs(&caps).unwrap();
        let mk = |name: String,
                  kind: GraphKind,
                  batch: usize,
                  cap: usize,
                  prefill: usize,
                  handle: usize,
                  ns: u64| GraphDescriptor {
            name,
            kind,
            sampling_mode: SamplingMode::General,
            confidence_width: 0,
            draft_tokens: 0,
            handle,
            batch_capacity: batch,
            token_capacity: cap,
            packed_token_capacity: 0,
            prefill_capacity: prefill,
            estimated_duration_ns: ns,
            input_bindings: vec![],
            tuned_bindings: vec![],
            output_bindings: vec![],
            grammar_delivery: false,
        };
        let mut graphs = vec![
            mk("init-1".into(), GraphKind::Init, 1, 1, 0, 1, MS),
            mk("decode-1".into(), GraphKind::Decode, 1, 1, 0, 2, 20 * MS),
            mk("snap-1".into(), GraphKind::Snapshot, 1, 1, 0, 3, MS),
        ];
        for (i, &c) in caps.iter().enumerate() {
            let ms = 10 + (c as u64) / 32;
            graphs.push(mk(format!("p-{c}"), GraphKind::Prefill, 1, c, 0, 100 + i, ms * MS));
            graphs.push(mk(
                format!("t-{c}"),
                GraphKind::TerminalPrefill,
                1,
                c,
                0,
                200 + i,
                (ms + 2) * MS,
            ));
        }
        if with_mixed {
            let mixed_caps = [(2usize, 1usize, 1024usize), (2, 1, 2048), (2, 1, 8192)];
            for (i, &(b, w, p)) in mixed_caps.iter().enumerate() {
                // Keep Mixed strictly faster than pure prefill so the TTFT guard selects Mixed.
                let ms = 8 + (p as u64) / 64;
                graphs.push(mk(format!("m-{p}"), GraphKind::Mixed, b, w, p, 300 + i, ms * MS));
            }
            s.mixed_graphs(&mixed_caps).unwrap();
        }
        s.measured_graph_durations(&graphs).unwrap();
        s
    };

    // Case 1: Pure prefill with age_price == 0.0 (no active decoders) under ttft_max_chunk = 2048.
    // Interior checkpoint cut at 768 passes estimated_checkpoint_cut but fails snapshot quoting once
    // free_snapshots is exhausted; resize_prefill must stay within ttft_max_chunk instead of
    // expanding to 8192.
    let mut pure = build(
        false,
        PolicyConfig {
            ttft_target_ms: 50.0,
            ttft_max_chunk: 2048,
            checkpoint_extra_work_fraction: 1.0,
            ..PolicyConfig::default()
        },
    );
    let prompt = add(&mut pure, 1, 24_000, 64);
    pure.request_mut(prompt).unwrap().message_boundaries = vec![768, 24_000];
    initialize(&mut pure, prompt);
    pure.now_ns = 100 * MS;
    pure.free_snapshots.clear();
    {
        let req = pure.request(prompt).unwrap();
        assert_eq!(pure.estimated_checkpoint_cut(req), Some(768));
        assert_eq!(pure.checkpoint_cut(req), Some(24_000));
    }
    let (_, age_price, _) = pure.lane_values(pure.window_remaining().unwrap());
    assert_eq!(age_price, 0.0);
    let plan = pure.plan().unwrap();
    assert_eq!(plan.kind, GraphKind::Prefill);
    assert!(
        plan.token_capacity <= 2048 && plan.lanes[0].tokens <= 2048,
        "pure prefill resize_prefill must respect ttft_max_chunk=2048 when age_price==0, got cap={} tokens={}",
        plan.token_capacity,
        plan.lanes[0].tokens
    );

    // Case 2: Mixed graph under ttft_max_chunk = 2048, both with age_price > 0 and age_price == 0.
    for (label, policy) in [
        (
            "balanced (age_price > 0)",
            PolicyConfig {
                ttft_target_ms: 50.0,
                ttft_max_chunk: 2048,
                checkpoint_extra_work_fraction: 1.0,
                ..PolicyConfig::default()
            },
        ),
        (
            "throughput (age_price == 0)",
            PolicyConfig {
                ttft_target_ms: 50.0,
                ttft_max_chunk: 2048,
                checkpoint_extra_work_fraction: 1.0,
                ..PolicyConfig::throughput()
            },
        ),
    ] {
        let mut mixed = build(true, policy);
        let decoder = add(&mut mixed, 1, 256, 128);
        ready(&mut mixed, &[decoder]);
        let overdue = add(&mut mixed, 2, 24_000, 64);
        mixed.request_mut(overdue).unwrap().message_boundaries = vec![768, 24_000];
        initialize(&mut mixed, overdue);
        mixed.now_ns = 100 * MS;
        mixed.free_snapshots.clear();
        {
            let req = mixed.request(overdue).unwrap();
            assert_eq!(mixed.estimated_checkpoint_cut(req), Some(768));
            assert_eq!(mixed.checkpoint_cut(req), Some(24_000));
        }
        let plan = mixed.plan().unwrap();
        assert_eq!(
            plan.kind,
            GraphKind::Mixed,
            "{label}: expected Mixed plan for overdue prompt with active decoder"
        );
        let mixed_step = plan.step.mixed.as_ref().unwrap();
        let prefill_tokens = plan.lanes[mixed_step.prefill_row.unwrap()].tokens;
        assert!(
            mixed_step.prefill_capacity <= 2048 && prefill_tokens <= 2048,
            "{label}: Mixed resize_prefill must respect ttft_max_chunk=2048, got prefill_cap={} tokens={}",
            mixed_step.prefill_capacity,
            prefill_tokens
        );
    }
}

#[test]
fn mixed_resize_prefill_and_discovery_respect_async_grammar_coverage() {
    use crate::execution::GraphDescriptor;

    let build = |measured: bool| {
        let mut s = RequestScheduler::new(
            [9; 32],
            SchedulerLimits {
                max_active: 4,
                request_slots: 4,
                max_sequence_tokens: 4_096,
                prefill_chunk_size: 2_048,
                pages: 1_024,
                snapshots: 8,
            },
            SchedulerCapabilities {
                completion_token_capacity: 1,
                vocabulary: 1024,
                page_tokens: 128,
                vision: crate::model::VisionCapabilities::disabled(),
                extra_features_per_image: 0,
                draft_pages_per_request: 0,
                completion_inputs: vec![],
                // Only Mixed(2, 1, 2048) declares grammar_delivery; Mixed(2, 1, 1024) does not.
                async_grammar_graphs: vec![
                    (GraphKind::Decode, 1, 0, 1, 0, 0),
                    (GraphKind::Prefill, 1, 0, 512, 0, 0),
                    (GraphKind::Prefill, 1, 0, 1024, 0, 0),
                    (GraphKind::Prefill, 1, 0, 2048, 0, 0),
                    (GraphKind::TerminalPrefill, 1, 0, 512, 0, 0),
                    (GraphKind::TerminalPrefill, 1, 0, 1024, 0, 0),
                    (GraphKind::TerminalPrefill, 1, 0, 2048, 0, 0),
                    (GraphKind::Mixed, 2, 0, 1, 0, 2048),
                ],
                speculative_allocations: vec![],
                state_rows_per_request: None,
                core_parameters: vec![],
            },
        )
        .unwrap();
        s.policy = PolicyConfig {
            checkpoint_extra_work_fraction: 1.0,
            ..PolicyConfig::default()
        };
        s.prefill_graphs(&[512, 1024, 2048]).unwrap();
        s.terminal_prefill_graphs(&[512, 1024, 2048]).unwrap();
        s.mixed_graphs(&[(2, 1, 1024), (2, 1, 2048)]).unwrap();
        let mk = |name: &str,
                  kind: GraphKind,
                  batch: usize,
                  cap: usize,
                  prefill: usize,
                  handle: usize,
                  ns: u64,
                  gd: bool| GraphDescriptor {
            name: name.into(),
            kind,
            sampling_mode: SamplingMode::General,
            confidence_width: 0,
            draft_tokens: 0,
            handle,
            batch_capacity: batch,
            token_capacity: cap,
            packed_token_capacity: 0,
            prefill_capacity: prefill,
            estimated_duration_ns: ns,
            input_bindings: vec![],
            tuned_bindings: vec![],
            output_bindings: vec![],
            grammar_delivery: gd,
        };
        let mut graphs = vec![
            mk("init-1", GraphKind::Init, 1, 1, 0, 1, MS, false),
            mk("decode-1", GraphKind::Decode, 1, 1, 0, 2, 20 * MS, true),
            mk("snap-1", GraphKind::Snapshot, 1, 1, 0, 3, MS, false),
            mk("p-512", GraphKind::Prefill, 1, 512, 0, 10, 10 * MS, true),
            mk("p-1024", GraphKind::Prefill, 1, 1024, 0, 4, 25 * MS, true),
            mk("p-2048", GraphKind::Prefill, 1, 2048, 0, 5, 40 * MS, true),
            mk("t-512", GraphKind::TerminalPrefill, 1, 512, 0, 11, 11 * MS, true),
            mk("t-1024", GraphKind::TerminalPrefill, 1, 1024, 0, 6, 26 * MS, true),
            mk("t-2048", GraphKind::TerminalPrefill, 1, 2048, 0, 7, 41 * MS, true),
        ];
        if measured {
            // Keep Mixed graphs strictly faster than solo prefill/decode, and close enough in
            // latency that a 2-lane Mixed(2, 1, 2048) (prefill + decoder) outranks a 1-lane
            // Mixed(2, 1, 1024) (prefill only) before resize_prefill runs.
            graphs.push(mk("m-1024", GraphKind::Mixed, 2, 1, 1024, 8, 5_900_000, false));
            graphs.push(mk("m-2048", GraphKind::Mixed, 2, 1, 2048, 9, 6_000_000, true));
        } else {
            graphs.push(mk("m-1024", GraphKind::Mixed, 2, 1, 1024, 8, 0, false));
            graphs.push(mk("m-2048", GraphKind::Mixed, 2, 1, 2048, 9, 0, true));
        }
        s.measured_graph_durations(&graphs).unwrap();
        s
    };

    // Case 1 & 2: checkpoint-cut adjustment in resize_prefill must not shrink Mixed(2, 1, 2048)
    // down to Mixed(2, 1, 1024) (which lacks grammar_delivery) when either the prefill lane or
    // the decode lane runs with async_grammar == true.
    for (label, prefill_async, decode_async) in [
        ("prefill lane async_grammar", true, false),
        ("decode lane async_grammar", false, true),
    ] {
        let mut s = build(true);
        let decoder = add(&mut s, 1, 256, 64);
        ready(&mut s, &[decoder]);
        if decode_async {
            let req = s.request_mut(decoder).unwrap();
            req.grammar_constrained = true;
            req.async_grammar = true;
        }
        let prefill = add(&mut s, 2, 1024, 64);
        {
            let req = s.request_mut(prefill).unwrap();
            req.message_boundaries = vec![768, 1024];
            if prefill_async {
                req.grammar_constrained = true;
                req.async_grammar = true;
            }
        }
        initialize(&mut s, prefill);
        // Exhaust free snapshots so estimated_checkpoint_cut (768) differs from
        // checkpoint_cut (1024), forcing available_plan_inner through resize_prefill.
        s.free_snapshots.clear();
        {
            let req = s.request(prefill).unwrap();
            assert_eq!(s.estimated_checkpoint_cut(req), Some(768));
            assert_eq!(s.checkpoint_cut(req), Some(1024));
            assert_eq!(s.prefill_work(req, 2048), 768);
            assert_eq!(s.prefill_work_through(req, 2048, Some(1024)), 1024);
        }
        let plan = s.plan().unwrap();
        assert_eq!(plan.kind, GraphKind::Mixed, "{label}: expected Mixed plan");
        assert_eq!(
            plan.lanes.len(),
            2,
            "{label}: expected both prefill and decode lanes in Mixed plan"
        );
        let mixed_step = plan.step.mixed.as_ref().unwrap();
        assert_eq!(
            mixed_step.prefill_capacity, 2048,
            "{label}: resize_prefill must not shrink onto Mixed(2, 1, 1024) without grammar_delivery"
        );
        assert_eq!(plan.lanes[mixed_step.prefill_row.unwrap()].tokens, 1024);
    }

    // Case 3: unmeasured Mixed(2, 1, 2048) discovery must not be suppressed by smaller
    // Mixed(2, 1, 1024) when Mixed(2, 1, 1024) is disallowed for active async-grammar requests.
    let mut s = build(false);
    let decoder = add(&mut s, 1, 256, 64);
    ready(&mut s, &[decoder]);
    {
        let req = s.request_mut(decoder).unwrap();
        req.grammar_constrained = true;
        req.async_grammar = true;
    }
    let prefill = add(&mut s, 2, 1024, 64);
    {
        let req = s.request_mut(prefill).unwrap();
        req.grammar_constrained = true;
        req.async_grammar = true;
    }
    initialize(&mut s, prefill);
    let plan = s.plan().unwrap();
    assert_eq!(
        plan.kind,
        GraphKind::Mixed,
        "unmeasured Mixed(2, 1, 2048) must be discovered when Mixed(2, 1, 1024) lacks grammar_delivery"
    );
    assert_eq!(plan.step.mixed.as_ref().unwrap().prefill_capacity, 2048);

    // Case 4: unmeasured Mixed(2, 1, 2048) decode-only discovery must not be suppressed when an
    // unconstrained decoder is co-active with an async-grammar decoder and Mixed(2, 1, 1024)
    // lacks grammar_delivery.
    let mut s = build(false);
    let unconstrained_decoder = add(&mut s, 1, 256, 64);
    let constrained_decoder = add(&mut s, 2, 256, 64);
    ready(&mut s, &[unconstrained_decoder, constrained_decoder]);
    {
        let req = s.request_mut(constrained_decoder).unwrap();
        req.grammar_constrained = true;
        req.async_grammar = true;
    }
    let plan = s.plan().unwrap();
    assert_eq!(
        plan.kind,
        GraphKind::Mixed,
        "unmeasured Mixed(2, 1, 2048) decode-only must not be skipped while a co-active async-grammar decoder requires it"
    );
    assert_eq!(plan.lanes.len(), 2);
    assert_eq!(plan.step.mixed.as_ref().unwrap().prefill_capacity, 2048);
}

#[test]
fn audio_encode_lifecycle_guards_ttft_and_packed_prefill_exclusion() {
    let mut scheduler = engine(4, false);
    let mut graphs = super::tests::duration_graphs(4);
    graphs.push(crate::execution::GraphDescriptor {
        name: "audio_encode".into(),
        kind: GraphKind::AudioEncode,
        sampling_mode: SamplingMode::General,
        handle: 99,
        batch_capacity: 1,
        token_capacity: 1,
        packed_token_capacity: 0,
        prefill_capacity: 0,
        draft_tokens: 0,
        confidence_width: 0,
        grammar_delivery: false,
        estimated_duration_ns: MS,
        input_bindings: vec![],
        output_bindings: vec![],
        tuned_bindings: vec![],
    });
    scheduler.measured_graph_durations(&graphs).unwrap();
    scheduler.set_audio_input_slots(2);
    scheduler
        .packed_prefill_graphs(&[(GraphKind::Prefill, 2, 64, 128)])
        .unwrap();

    let audio_req = add(&mut scheduler, 1, 32, 8);
    let audio_req2 = add(&mut scheduler, 2, 32, 8);
    let text_req = add(&mut scheduler, 3, 32, 8);

    // assign_audio_input succeeds once, consumes slot 0 while slot 1 remains free, and rejects a
    // second call on the same request via the once-only guard (not Capacity).
    assert!(scheduler.has_available_audio_slot());
    assert_eq!(scheduler.free_audio_slot_count(), 2);
    let slot = scheduler.assign_audio_input(audio_req).unwrap();
    assert_eq!(slot, 0);
    assert!(scheduler.has_available_audio_slot());
    assert_eq!(scheduler.free_audio_slot_count(), 1);
    let dup_err = scheduler
        .assign_audio_input(audio_req)
        .expect_err("assign_audio_input must enforce its once-only guard");
    assert!(
        dup_err
            .to_string()
            .contains("audio reference must be assigned once"),
        "unexpected error: {dup_err}"
    );
    assert_eq!(scheduler.assign_audio_input(audio_req2).unwrap(), 1);
    assert!(!scheduler.has_available_audio_slot());
    assert_eq!(scheduler.free_audio_slot_count(), 0);
    assert!(
        matches!(
            scheduler.assign_audio_input(text_req),
            Err(crate::Error::Admission(crate::AdmissionError::Capacity(_)))
        ),
        "third request must fail with Capacity when audio slots are exhausted"
    );
    scheduler.cancel(audio_req2).unwrap();
    assert_eq!(scheduler.free_audio_slot_count(), 1);

    // Phase begins at Initialize (for cold start) -> AudioEncode -> Prefill.
    // While audio_encode_pending is true, following_kind must withhold Prefill from Init.
    {
        let live = scheduler.request(audio_req).unwrap();
        assert!(live.audio_encode_pending);
        assert!(
            scheduler.following_kind(live, GraphKind::Init).is_none(),
            "following_kind must withhold Prefill while audio_encode_pending is true"
        );
        assert_eq!(
            scheduler.following_kind(live, GraphKind::AudioEncode),
            Some(GraphKind::Prefill)
        );
    }

    // Initialize both requests; audio_req moves to RequestPhase::AudioEncode (awaiting_first_token == true).
    initialize(&mut scheduler, audio_req);
    initialize(&mut scheduler, text_req);
    assert_eq!(
        scheduler.request(audio_req).unwrap().phase,
        RequestPhase::AudioEncode
    );
    assert!(policy::awaiting_first_token(
        scheduler.request(audio_req).unwrap()
    ));

    // TTFT guard and phase_plan must produce an AudioEncode candidate for audio_req.
    let (values, age_price, _) = scheduler.lane_values(0);
    let mut ttft = Vec::new();
    let mut curves = policy::CurveCache::new(false);
    scheduler.ttft_candidates(
        &mut ttft,
        scheduler.request(audio_req).unwrap(),
        &values,
        age_price,
        &mut curves,
    );
    assert!(
        ttft.iter().any(|c| c.kind == GraphKind::AudioEncode),
        "ttft_candidates must include GraphKind::AudioEncode"
    );
    let forced = scheduler.phase_plan(GraphKind::AudioEncode, Some(audio_req));
    assert_eq!(forced.kind, GraphKind::AudioEncode);
    assert_eq!(forced.lanes.len(), 1);
    assert_eq!(forced.lanes[0].request, audio_req);

    // Complete AudioEncode via normal plan() when audio_req is in AudioEncode -> advances to Prefill
    // while holding audio_slot 0.
    let mut saw_audio_encode = false;
    for _ in 0..16 {
        let planned = step(&mut scheduler, 0);
        if planned.kind == GraphKind::AudioEncode {
            saw_audio_encode = true;
            break;
        }
    }
    assert!(saw_audio_encode, "scheduler.plan() must schedule GraphKind::AudioEncode");
    assert_eq!(scheduler.request(audio_req).unwrap().phase, RequestPhase::Prefill);
    assert!(!scheduler.request(audio_req).unwrap().audio_encode_pending);
    assert_eq!(scheduler.request(audio_req).unwrap().audio_slot, Some(0));

    // Packed prefill must exclude the audio-conditioned request while admitting text-only requests.
    let text_req2 = add(&mut scheduler, 4, 32, 8);
    initialize(&mut scheduler, text_req2);
    assert!(!RequestScheduler::is_text_only_prefill_request(
        scheduler.request(audio_req).unwrap()
    ));
    assert!(RequestScheduler::is_text_only_prefill_request(
        scheduler.request(text_req2).unwrap()
    ));

    // Audio slot is retained until retirement and released back to free_audio_slots once retired.
    let fence = scheduler.completed();
    scheduler.cancel(audio_req).unwrap();
    assert_eq!(scheduler.free_audio_slot_count(), 2);
    assert!(scheduler.has_available_audio_slot());
    let _ = fence;
}

#[test]
fn winning_prefill_waits_for_observed_decode_or_speculative_service() {
    for generation in [GraphKind::Decode, GraphKind::Speculative] {
        let mut s = interactive_engine(2, generation == GraphKind::Speculative);
        let decoder = add(&mut s, 1, 64, 128);
        ready(&mut s, &[decoder]);
        let decode = s.plan().unwrap();
        assert_eq!(decode.kind, generation);
        assert!(!decode.requires_feedback);

        let prompt = add(&mut s, 2, 9_621, 128);
        initialize(&mut s, prompt);
        set_cost(&mut s, GraphKind::Prefill, 1, 4096, 8 * MS);
        let prefill = s.plan().unwrap();
        assert_eq!(prefill.kind, GraphKind::Prefill);
        assert_eq!(prefill.lanes[0].request, prompt);
        let fence = Fence(s.submitted.0 + 1);
        s.commit(&decode, fence).unwrap();

        // The queued decode projects a delivery, but cannot authorize the next chunk.
        assert!(s.plan().is_none(), "prefill must not follow projected {generation:?} service");
        let next = Fence(fence.0 + 1);
        assert!(s.commit(&prefill, next).is_err());
        s.advance_to(s.submissions[&fence].expected_finish_ns).unwrap();
        complete_timed(
            &mut s,
            &decode,
            fence,
            0,
            true,
            gpu_time(decode.estimated_duration_ns()),
        );

        let chunk = s.plan().unwrap();
        assert_eq!(chunk.kind, GraphKind::Prefill);
        assert_eq!(chunk.lanes[0].start_position, 0);
        s.commit(&chunk, next).unwrap();
        assert!(s.plan().is_none());
        complete(&mut s, &chunk, next, 0, false);
        assert_eq!(s.request(prompt).unwrap().consumed_tokens, chunk.lanes[0].tokens as u64);
    }
}

#[test]
fn disjoint_state_lifecycle_micrographs_chain_behind_text_and_block_following() {
    let mut s = interactive_engine(3, false);
    let decoder = add(&mut s, 1, 64, 128);
    ready(&mut s, &[decoder]);
    let newcomer = add(&mut s, 2, 128, 64);
    let resumer = add(&mut s, 3, 64, 64);
    initialize(&mut s, resumer);
    {
        let r = s.request_mut(resumer).unwrap();
        r.phase = RequestPhase::Resume;
        r.consumed_tokens = 64;
        r.scheduled_consumed = 64;
        r.generated_tokens = 0;
    }

    // Disjoint Init chains behind in-flight Decode, and blocks following frames until done.
    let dec = s.phase_plan(GraphKind::Decode, Some(decoder));
    let f1 = Fence(s.submitted.0 + 1);
    s.commit(&dec, f1).unwrap();
    let init = s.phase_plan(GraphKind::Init, Some(newcomer));
    assert!(s.plan_requires_feedback(&init));
    assert!(!s.plan_requires_empty_queue(&init));
    let f2 = Fence(f1.0 + 1);
    s.commit(&init, f2).unwrap();
    assert_eq!(s.submissions.len(), 2);
    assert!(s.plan().is_none());
    complete(&mut s, &dec, f1, 0, false);
    assert!(s.plan().is_none());
    complete(&mut s, &init, f2, 0, false);

    // Disjoint Resume chains behind in-flight Decode unless grammar-constrained.
    let dec2 = s.phase_plan(GraphKind::Decode, Some(decoder));
    let f3 = Fence(f2.0 + 1);
    s.commit(&dec2, f3).unwrap();
    let resume = s.phase_plan(GraphKind::Resume, Some(resumer));
    assert!(s.plan_requires_feedback(&resume));
    assert!(!s.plan_requires_empty_queue(&resume));
    s.request_mut(resumer).unwrap().grammar_constrained = true;
    assert!(
        s.plan_requires_empty_queue(&resume),
        "grammar-constrained Resume must still require an empty queue"
    );
    s.request_mut(resumer).unwrap().grammar_constrained = false;
    let resume = s.phase_plan(GraphKind::Resume, Some(resumer));
    assert!(!s.plan_requires_empty_queue(&resume));
    let f4 = Fence(f3.0 + 1);
    s.commit(&resume, f4).unwrap();
    assert_eq!(s.submissions.len(), 2);
    complete(&mut s, &dec2, f3, 0, false);
    complete(&mut s, &resume, f4, 0, false);
}

#[test]
fn pipelined_decode_and_speculative_error_drains_cleanly_without_forecast_pollution() {
    // Part 1: Pipelined Decode frames where Frame 1 errors (status == 3, error_code == 7)
    // and Frame 2 drains with status 1 (progressed beyond frozen counters OR zero-token) or status 2.
    for (frame2_status, gen_delta, tok_id) in [(1, 2i64, 42i64), (1, 0i64, -1i64), (2, 2i64, 42i64)]
    {
        let mut s = engine(1, false);
        let h = add(&mut s, 1, 64, 16);
        ready(&mut s, &[h]);
        let frozen_consumed = s.request(h).unwrap().consumed_tokens;
        let frozen_generated = s.request(h).unwrap().generated_tokens;
        let pre_error_prefix = s.request(h).unwrap().prefix;

        let frame1 = s.plan().unwrap();
        assert_eq!(frame1.kind, GraphKind::Decode);
        let f1 = Fence(s.submitted.0 + 1);
        s.commit(&frame1, f1).unwrap();

        let frame2 = s.plan().unwrap();
        assert_eq!(frame2.kind, GraphKind::Decode);
        let f2 = Fence(s.submitted.0 + 1);
        s.commit(&frame2, f2).unwrap();
        assert_eq!(s.request(h).unwrap().pending, 2);

        // Frame 1 fails with status == 3, error_code == 7.
        let mut rec1 = completion_records(&s, &frame1, f1, 0);
        let r1 = &mut rec1[h.slot as usize];
        r1.status = 3;
        r1.error_code = 7;
        r1.consumed_tokens = frozen_consumed as i64;
        r1.generated_tokens = frozen_generated as i64;
        r1.token_id = -1;
        let out1 = s.complete(f1, &rec1, gpu_time(MS)).unwrap();
        assert!(out1.is_empty());
        assert_eq!(s.request(h).unwrap().phase, RequestPhase::Finishing);
        assert_eq!(s.request(h).unwrap().error_code, Some(7));
        assert_eq!(s.request(h).unwrap().pending, 1);

        // Frame 2 drains with progressed/zero-token counters relative to frozen pre-error state.
        let mut rec2 = completion_records(&s, &frame2, f2, 0);
        let r2 = &mut rec2[h.slot as usize];
        r2.status = frame2_status;
        r2.error_code = 0;
        r2.consumed_tokens = (frame2.lanes[0].start_position + frame2.lanes[0].tokens as u64) as i64;
        r2.generated_tokens = frozen_generated as i64 + gen_delta;
        r2.token_id = tok_id;
        let out2 = s
            .complete(f2, &rec2, gpu_time(MS))
            .expect("draining pipelined Decode frame on errored request must succeed");
        assert!(out2.is_empty());
        let req = s.request(h).unwrap();
        assert_eq!(req.phase, RequestPhase::Finishing);
        assert_eq!(req.error_code, Some(7));
        assert_eq!(req.consumed_tokens, frozen_consumed);
        assert_eq!(req.generated_tokens, frozen_generated);
        assert_eq!(req.pending, 0);
        assert_eq!(s.finish(h).unwrap(), pre_error_prefix);
        s.assert_idle().unwrap();
    }

    // Part 2: Pipelined packed Speculative frames (with GPU confidence sidecar) where Frame 1
    // errors and Frame 2 drains with status 1 or 2 and emitted_count > 0 (or zero-token status 1).
    // Must drain cleanly, emit no tokens, skip acceptance observation, and NOT pollute `self.forecasts`.
    for (frame2_status, vec_emitted, accepted_drafts, counter_delta) in [
        (1, 2i64, 1i64, 4i64),
        (2, 2i64, 1i64, 4i64),
        (1, 0i64, 0i64, 0i64),
    ] {
        let mut s = single_lane_packed_engine(64);
        let h = add(&mut s, 5, 64, 16);
        ready(&mut s, &[h]);
        let frozen_consumed = s.request(h).unwrap().consumed_tokens;
        let frozen_generated = s.request(h).unwrap().generated_tokens;
        let pre_error_prefix = s.request(h).unwrap().prefix;

        let frame1 = s.plan().unwrap();
        assert_eq!(frame1.kind, GraphKind::Speculative);
        let f1 = Fence(s.submitted.0 + 1);
        s.commit(&frame1, f1).unwrap();

        let frame2 = s.plan().unwrap();
        assert_eq!(frame2.kind, GraphKind::Speculative);
        let f2 = Fence(s.submitted.0 + 1);
        s.commit(&frame2, f2).unwrap();
        assert_eq!(s.request(h).unwrap().pending, 2);

        // Frame 1 fails with status == 3, error_code == 7.
        let mut rec1 = packed_completion_records(&s, &frame1, f1, 0);
        let r1 = &mut rec1[h.slot as usize];
        r1.status = 3;
        r1.error_code = 7;
        r1.consumed_tokens = frozen_consumed as i64;
        r1.generated_tokens = frozen_generated as i64;
        r1.token_id = -1;
        let v1 = r1.vector.as_mut().unwrap();
        v1.emitted_count = 0;
        v1.accepted_drafts = 0;
        v1.tokens.fill(-1);
        let out1 = s
            .complete_packed_round(f1, &rec1, gpu_time(MS), &[vec![0.5; 15]])
            .unwrap();
        assert!(out1.is_empty());
        assert_eq!(s.request(h).unwrap().error_code, Some(7));
        assert_eq!(s.request(h).unwrap().phase, RequestPhase::Finishing);

        let pop_before = s.forecasts.population.clone();
        let req_forecast_before = s.forecasts.has_request_forecast(h);

        // Frame 2 drains with GPU confidence sidecar (0.95) and progressed counters.
        let mut rec2 = packed_completion_records(&s, &frame2, f2, accepted_drafts as usize);
        let r2 = &mut rec2[h.slot as usize];
        r2.status = frame2_status;
        r2.error_code = 0;
        r2.consumed_tokens = frozen_consumed as i64 + counter_delta;
        r2.generated_tokens = frozen_generated as i64 + counter_delta;
        let v2 = r2.vector.as_mut().unwrap();
        v2.emitted_count = vec_emitted;
        v2.accepted_drafts = accepted_drafts;
        if vec_emitted == 0 {
            v2.tokens.fill(-1);
            r2.token_id = -1;
        } else {
            r2.token_id = v2.tokens[vec_emitted as usize - 1];
        }
        let out2 = s
            .complete_packed_round(f2, &rec2, gpu_time(MS), &[vec![0.95; 15]])
            .expect("draining pipelined Speculative frame on errored request must succeed");
        assert!(out2.is_empty());
        let req = s.request(h).unwrap();
        assert_eq!(req.phase, RequestPhase::Finishing);
        assert_eq!(req.error_code, Some(7));
        assert_eq!(req.consumed_tokens, frozen_consumed);
        assert_eq!(req.generated_tokens, frozen_generated);
        assert_eq!(req.pending, 0);
        assert_eq!(req.acceptance.rounds(), 0);
        assert_eq!(
            s.forecasts.population, pop_before,
            "draining errored speculative lane must not pollute forecast population"
        );
        assert_eq!(
            s.forecasts.has_request_forecast(h),
            req_forecast_before,
            "draining errored speculative lane must not create per-request forecast state"
        );
        assert_eq!(s.finish(h).unwrap(), pre_error_prefix);
        s.assert_idle().unwrap();
    }
}

#[test]
fn prefill_only_excludes_snapshot_age_pricing_and_awaiting_first_token() {
    let mut s = engine(4, false);
    s.policy.checkpoint_extra_work_fraction = 1.0;

    // 1. Interior (non-terminal) Snapshot for a normal decode request must NOT count as servicing
    //    an age-priced terminal cleanup lane, and once a normal request has generated a token it
    //    is no longer awaiting_first_token even while in Snapshot phase.
    let normal = add(&mut s, 1, 128, 8);
    assert!(policy::awaiting_first_token(s.request(normal).unwrap()));
    execute_phase(&mut s, GraphKind::Init, normal);
    execute_phase(&mut s, GraphKind::Prefill, normal);
    if let Some(req) = s.slots[normal.slot as usize].request.as_mut() {
        req.phase = RequestPhase::Snapshot;
        req.consumed_tokens = 64;
        req.generated_tokens = 0;
        req.boundary_capture = Some(BoundaryCapture {
            kind: BoundaryKind::Message,
            snapshot: SnapshotId(0),
            consumed_tokens: 64,
            resume: RequestPhase::Prefill,
            role: RetentionRole::Anchor,
        });
    }
    let interior_snap = Candidate {
        draft_tokens: 0,
        kind: GraphKind::Snapshot,
        mask: 1u64 << normal.slot,
        batch: 1,
        capacity: 1,
        packed_token_capacity: 1,
        prefill_capacity: 0,
        prefill_slot: None,
        work: 1,
        duration_ns: MS,
        rate: ValueRate::new(MS, 0.0, 0.0),
        feedback: true,
        cold_seed_prefill: false,
        host_lengths: None,
    };
    assert!(
        !s.candidate_services_age_priced_lane(&interior_snap),
        "interior non-terminal Snapshot must not service an age-priced lane"
    );

    // Marking the normal request as already having generated a token clears awaiting_first_token,
    // and clearing boundary_capture turns its Snapshot into terminal cleanup (age-priced).
    if let Some(req) = s.slots[normal.slot as usize].request.as_mut() {
        req.generated_tokens = 1;
    }
    assert!(
        !policy::awaiting_first_token(s.request(normal).unwrap()),
        "request with generated_tokens > 0 must not be awaiting_first_token"
    );
    if let Some(req) = s.slots[normal.slot as usize].request.as_mut() {
        req.boundary_capture = None;
    }
    assert!(
        s.candidate_services_age_priced_lane(&interior_snap),
        "terminal cleanup Snapshot for non-prefill_only request must service an age-priced lane"
    );
    s.cancel(normal).unwrap();

    // 2. A prefill_only request is never awaiting_first_token and its terminal Snapshot is never
    //    age-priced.
    let po = s
        .admit(RequestSpec {
            prompt: vec![7; 64],
            message_boundaries: Vec::new(),
            conditioning: Vec::new(),
            max_new_tokens: 0,
            grammar_constrained: false,
            prompt_logprobs: false,
            prefill_only: true,
            growable_output: false,
            preserve_message_anchor: true,
            cache_write_policy: Default::default(),
        })
        .unwrap();
    assert!(!policy::awaiting_first_token(s.request(po).unwrap()));
    if let Some(req) = s.slots[po.slot as usize].request.as_mut() {
        req.phase = RequestPhase::Snapshot;
        req.consumed_tokens = 64;
        req.boundary_capture = None;
    }
    let po_snap = Candidate {
        mask: 1u64 << po.slot,
        ..interior_snap
    };
    assert!(
        !s.candidate_services_age_priced_lane(&po_snap),
        "prefill_only Snapshot must never count as age-priced terminal cleanup"
    );
    s.cancel(po).unwrap();
}
