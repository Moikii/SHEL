// Run with: node --test "web/*.test.js"
import assert from "node:assert/strict";
import { test } from "node:test";

import { ALL_CARDS, JassGame, SUITS, TOTAL_POINTS, cardName, trickPoints, trickWinner } from "./jass.js";

test("all cards sum up to 157 with every trump", () => {
  for (const trump of Object.keys(SUITS)) {
    const tricks = [];
    for (let i = 0; i < ALL_CARDS.length; i += 4) tricks.push(ALL_CARDS.slice(i, i + 4));
    const total = tricks.reduce(
      (sum, trick, i) => sum + trickPoints(trick, trump, i === tricks.length - 1),
      0,
    );
    assert.equal(total, TOTAL_POINTS);
  }
});

test("trick winner", () => {
  const cases = [
    [["h6", "ha", "hx", "hk"], "s", 1], // highest card of the leading suit
    [["h6", "ea", "la", "h7"], "s", 3], // other suits never win
    [["ha", "hk", "s6", "hx"], "s", 2], // any trump beats the leading suit
    [["sa", "s9", "su", "sk"], "s", 2], // trump Unter > trump nine > trump ace
    [["h6", "s6", "s9", "hx"], "s", 2], // the higher of two trumps wins
  ];
  for (const [trick, trump, winner] of cases) assert.equal(trickWinner(trick, trump), winner);
});

test("card names", () => {
  assert.equal(cardName("hu"), "Herz Unter");
  assert.equal(cardName("lx"), "Laub Zehn");
});

test("a card only counts after several frames", () => {
  const game = new JassGame({ players: 2, trump: "h", stableFrames: 3 });
  game.update(["h6"]);
  assert.equal(game.playedCards.size, 0);
  game.update(["h6"]);
  game.update(["h6"]);
  assert.deepEqual([...game.playedCards], ["h6"]);
});

test("a full game sums up to 157", () => {
  const game = new JassGame({ players: 4, trump: "h", stableFrames: 1 });
  const table = [];
  for (const card of ALL_CARDS) {
    table.push(card); // cards of earlier tricks stay on the table
    game.update(table);
  }
  assert.ok(game.finished);
  assert.equal(game.scores.reduce((a, b) => a + b), TOTAL_POINTS);
});
