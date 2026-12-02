// The wake word hint's timing, with short intervals: shown as Iris falls
// asleep, hidden, shown again each interval, and gone once stopped. The
// clock is the test's (node:test's mock timers), so the times are exact on
// any machine, however busy.
//
//   npm run test:wake-hint

import assert from "node:assert/strict";
import { beforeEach, mock, test } from "node:test";

import { wakeHint } from "../src/lib/wakehint.ts";

beforeEach((t) => {
  mock.timers.enable({ apis: ["setTimeout", "Date"], now: 0 });
  t.after(() => mock.timers.reset());
});

/** Move the clock on a millisecond at a time: a single tick jumps to its end
 *  before the timers due on the way run, and the ones they set would start
 *  from there. */
function advance(ms) {
  for (let i = 0; i < ms; i++) mock.timers.tick(1);
}

test("the hint shows at once, then again every interval, until stopped", () => {
  const changes = [];
  const stop = wakeHint((on) => changes.push({ on, at: Date.now() }), { first: 100, every: 300, length: 60 });
  assert.deepEqual(changes, [{ on: true, at: 0 }], "the hint is not shown at once");
  advance(750);
  stop();
  // Shown at 0 for 100 ms, at 300 and 600 for 60 ms each, then stopped
  assert.deepEqual(changes, [
    { on: true, at: 0 },
    { on: false, at: 100 },
    { on: true, at: 300 },
    { on: false, at: 360 },
    { on: true, at: 600 },
    { on: false, at: 660 },
    { on: false, at: 750 },
  ]);
  advance(1000);
  assert.equal(changes.length, 7, "the hint came back after it was stopped");
});

test("stopped while hidden, the hint stays hidden", () => {
  const changes = [];
  const stop = wakeHint((on) => changes.push(on), { first: 20, every: 200, length: 20 });
  advance(80);
  stop();
  advance(1000);
  assert.deepEqual(changes, [true, false, false]);
});
