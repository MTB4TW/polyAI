# What polybots-engine needs for live views of every opponent (`Batch.seat_views`)

*nplayers, Dec 17 2026. Not applied: the installed `engine_fast` 0.2.0 (built from `~/polybots-engine`) is
unchanged, and nothing outside this repository was modified.*

## Why

`engine_fast.Batch.other_views()` returns one view per slot: the seat **after the player to move** in turn order
(`batch/src/outputs.rs::other_view` → `turns::other_seat`). In a 2-seat game that is the whole opponent. In a 3- or
4-seat game, at the learner's decision, it is only opponent slot 0 (offset 1). The privileged critic's merged view
and the reward's per-side state (`polybots_env._combat_states`) therefore described one opponent (REPORT §4.10 item 1).

`POLYVISION_ALL_OPPONENT_VIEWS=1` (this branch) fixes that on the Python side. For a further opponent (offset 2, 3)
it uses, in this order:

1. **live**: `Batch.seat_views(seats)` if the engine has it (the call specified below);
2. **stale**: that seat's own view from its last decision (`EngineGame` keeps every seat's last fetched view when the
   flag is on), patched with the learner's current view on every tile the learner has explored
   (`polybots_env.patch_stale_view`). Between that seat's last decision and the learner's decision only the seats in
   between (and the learner) have moved, and Polytopia's explored tiles stay visible, so the patch makes the stale view
   current wherever the learner can see. It stays stale only on tiles the learner has never explored.

With today's engine (0.2.0) path 2 is what runs. Adding the call below switches to path 1 with no Python change
(`EngineGame._live_seat_view` and `engine_batch._CachedBatch.seat_views` already call it when present).

## The call

```
Batch.seat_views(seats: int32[games]) -> (tiles, scalars, players, tech)
```

- `seats[i]`: the engine seat (player id, 1-based as in `views()`' `viewer`) whose own view slot `i` should give;
  `-1`: none.
- Laid out exactly as `views()` / `other_views()`; rows of a slot that is not playing, with `seats[i] < 0`, or
  whose seat is not a player of that game, are `-1`.
- The same privilege as `other_views`: needs `outputs=("other_view",)`, refused while any slot holds a `load`ed live
  game (there the other seats are real opponents' hidden information).
- No rule changes: it is `view::write(g, t, seat, &mut out)` for an arbitrary seat, the function `other_view`
  already calls for the next seat.

## The patch (against polybots-engine 73c9bc3, untested: needs a Rust build)

`batch/src/outputs.rs`, next to `pub fn other_view`:

```rust
/// The own view of player `seat` of `g` (any seat, for the privileged critic): what
/// `Batch::seat_view` gives. None when `seat` is not a player of `g` (or is Nature).
pub fn seat_view(g: &Game, t: &Tables, seat: i32) -> Result<Option<View>, String> {
    if seat == 255 || !g.players.iter().any(|p| p.action.id == seat) {
        return Ok(None);
    }
    let mut out = View::default();
    view::write(g, t, seat, &mut out)?;
    Ok(Some(out))
}
```

and in `impl Batch` (same file), next to `pub fn other_view`:

```rust
    /// Player `seat`'s own view of `slot`'s game (`seat_view`), for the privileged critic only.
    /// None when the slot is not playing or `seat` is not one of its players. Refused for a
    /// loaded game, as `other_view`.
    pub fn seat_view(&self, slot: usize, seat: i32) -> Result<Option<View>, String> {
        if self.slots.get(slot).is_some_and(|s| s.seat.is_some()) {
            return Err("seat_view is not given for a loaded game".into());
        }
        Ok(self
            .playing(slot)
            .map(|(g, _)| seat_view(g, &self.tables, seat))
            .transpose()?
            .flatten())
    }
```

`python/src/lib.rs`, in `impl Inner` (CPU only; the GPU backend would need a device kernel, so it refuses):

```rust
    fn seat_view(&mut self, slot: usize, seat: i32) -> Result<Option<Cow<'_, View>>, String> {
        match self {
            Inner::Cpu(b) => Ok(b.seat_view(slot, seat)?.map(Cow::Owned)),
            #[cfg(feature = "cuda")]
            Inner::Gpu(_) => Err("seat_views: the cpu backend only".into()),
        }
    }
```

`view_arrays` gains a `seats: Option<&[i32]>` argument (None for `views` / `other_views`, unchanged); its per-slot
choice becomes:

```rust
            let v = match (other, seats) {
                (_, Some(s)) if s[i] < 0 => Ok(None),
                (_, Some(s)) => self.inner.seat_view(i, s[i]),
                (true, None) => self.inner.other_view(i),
                (false, None) => self.inner.view(i).map(|v| v.map(Cow::Borrowed)),
            };
```

and the Python method, next to `other_views`:

```rust
    /// Every slot's view of the seat `seats[i]` (-1: none), laid out as `views`; -1 rows where
    /// the slot is not playing or the seat is not a player. For a privileged critic only, as
    /// `other_views`. Needs `outputs=("other_view",)`.
    fn seat_views<'py>(&mut self, py: Python<'py>, seats: Vec<i32>) -> PyResult<Views<'py>> {
        self.asked("other_view")?;
        if seats.len() != self.inner.len() {
            return Err(refuse(format!("seat_views: {} seats for {} games", seats.len(), self.inner.len())));
        }
        self.view_arrays(py, true, Some(&seats))
    }
```

Tests to add on the engine side: for every decision of a few 3- and 4-seat games, `seat_views` of the mover equals
`views()`, of the next seat equals `other_views()`, and of a further seat equals `views()` at the moment that seat is
the mover with nothing played in between (it is a pure function of the state).

## Then, in this repository

Nothing to change. `tools/tests/test_nplayers_seat_heads.py::AllOpponentViewsEngineTest` asserts `live is False`
for further views on 0.2.0; with the new engine those views become `live is True` and that assertion should flip.
