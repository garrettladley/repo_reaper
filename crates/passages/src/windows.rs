use repo_reaper_one_indexed::OneIndexed;
use repo_reaper_ranking::MAX_PASSAGE_TERMS;
use repo_reaper_search_kernel::coverage_event;

/// Latest occurrence per term plus one slot for explicit locations.
/// Only the arrival of a previously absent term can increase coverage.
pub(super) struct Windows {
    previous: [usize; MAX_PASSAGE_TERMS + 1],
    active: Vec<(usize, i32)>,
    width: usize,
    best: (usize, i32),
}

impl Windows {
    pub(super) fn new(width: usize) -> Self {
        Self {
            previous: [0; MAX_PASSAGE_TERMS + 1],
            active: Vec::new(),
            width,
            best: (0, 0),
        }
    }

    #[inline]
    pub(super) fn record(&mut self, line: OneIndexed, id: usize, weight: i32) {
        let end = line.get();
        let Some((start, fresh)) = coverage_event(self.previous[id], end, self.width) else {
            return;
        };
        if fresh {
            // A renewed term replaces its expired entry. All earlier
            // positions of each retained term are already superseded.
            let mut score = weight;
            self.active.retain(|&(other, cost)| {
                if self.previous[other] <= start {
                    return false;
                }
                score += cost;
                true
            });
            self.active.push((id, weight));
            if score > self.best.1 {
                self.best = (start, score);
            }
        }
        self.previous[id] = end;
    }

    pub(super) fn best(&self) -> (usize, i32) {
        self.best
    }
}
