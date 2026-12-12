/**
 * Rules of Jass as played in Vorarlberg (Austria): card points, who wins a trick, and a score
 * keeper that is fed the cards the detector sees on the table.
 *
 * Cards are identified by two-character codes, which are also the class names of the model:
 * - first character: the suit, s Schelle, h Herz, e Eichel, l Laub
 * - second character: the rank, 6, 7, 8, 9, x (Zehn), u (Unter), o (Ober), k (König), a (Ass)
 * so "hu" is the Herz Unter and "lx" the Laub Zehn.
 *
 * One suit is trump: its Unter (20 points) and nine (14 points) become its highest cards, and
 * any trump beats every card of the other suits. The cards add up to 152 points, plus 5 points
 * for winning the last trick = 157.
 */

export const SUITS = { s: "Schelle", h: "Herz", e: "Eichel", l: "Laub" };
export const RANKS = {
  6: "6", 7: "7", 8: "8", 9: "9", x: "Zehn", u: "Unter", o: "Ober", k: "König", a: "Ass",
};
export const ALL_CARDS = Object.keys(SUITS).flatMap((suit) =>
  Object.keys(RANKS).map((rank) => suit + rank),
);
export const TOTAL_POINTS = 157;
export const LAST_TRICK_BONUS = 5;
export const PLAYER_COUNTS = [2, 3, 4, 5, 6];

// rank order from lowest to highest
const PLAIN_ORDER = ["6", "7", "8", "9", "x", "u", "o", "k", "a"];
const TRUMP_ORDER = ["6", "7", "8", "x", "o", "k", "a", "9", "u"];
const PLAIN_POINTS = { x: 10, u: 2, o: 3, k: 4, a: 11 };
const TRUMP_POINTS = { 9: 14, x: 10, u: 20, o: 3, k: 4, a: 11 };

function checkCard(card) {
  if (!ALL_CARDS.includes(card)) throw new Error(`Unknown card ${card}`);
}

function checkTrump(trump) {
  if (!(trump in SUITS)) throw new Error(`Unknown trump ${trump}`);
}

/** Human readable name, e.g. "hu" -> "Herz Unter". */
export function cardName(card) {
  checkCard(card);
  return `${SUITS[card[0]]} ${RANKS[card[1]]}`;
}

/** Points a single card is worth with the given trump. */
export function cardPoints(card, trump) {
  checkCard(card);
  checkTrump(trump);
  const points = card[0] === trump ? TRUMP_POINTS : PLAIN_POINTS;
  return points[card[1]] ?? 0;
}

/** Points of a trick, including the bonus if it is the last trick of the game. */
export function trickPoints(trick, trump, isLastTrick = false) {
  const points = trick.reduce((sum, card) => sum + cardPoints(card, trump), 0);
  return points + (isLastTrick ? LAST_TRICK_BONUS : 0);
}

/** Sortable strength of a card within a trick: trump > leading suit > discarded. */
function strength(card, leadSuit, trump) {
  if (card[0] === trump) return 200 + TRUMP_ORDER.indexOf(card[1]);
  if (card[0] === leadSuit) return 100 + PLAIN_ORDER.indexOf(card[1]);
  return 0;
}

/** Position (0-based, in playing order) of the card that wins the trick. */
export function trickWinner(trick, trump) {
  if (trick.length === 0) throw new Error("A trick needs at least one card");
  trick.forEach(checkCard);
  checkTrump(trump);
  const leadSuit = trick[0][0];
  let best = 0;
  trick.forEach((card, position) => {
    if (strength(card, leadSuit, trump) > strength(trick[best], leadSuit, trump)) best = position;
  });
  return best;
}

/**
 * Keeps track of played cards and scores for one game.
 *
 * The detector is noisy, so a card only counts as played once it was detected in `stableFrames`
 * consecutive frames. Every card can only be played once per game, so cards of earlier tricks
 * that still lie on the table are ignored. As soon as every player has played a card, the trick
 * is evaluated, the points go to the winner and the winner leads the next trick.
 */
export class JassGame {
  constructor({ players, trump, stableFrames = 3, teams = false }) {
    if (!PLAYER_COUNTS.includes(players)) {
      throw new Error(`Jass is played with ${PLAYER_COUNTS.join(", ")} players`);
    }
    if (stableFrames < 1) throw new Error("stableFrames must be at least 1");
    if (teams && players % 2) throw new Error("Teams need an even number of players");
    checkTrump(trump);
    Object.assign(this, { players, trump, stableFrames, teams });
    this.scores = new Array(players).fill(0);
    this.playedCards = new Set();
    this.currentTrick = [];
    this.leader = 0;
    this.tricks = [];
    this.recentFrames = [];
  }

  get totalTricks() {
    return Math.floor(ALL_CARDS.length / this.players);
  }

  get finished() {
    return this.tricks.length === this.totalTricks;
  }

  /** Index of the player whose card is expected next. */
  get nextPlayer() {
    return (this.leader + this.currentTrick.length) % this.players;
  }

  /** Players sitting opposite each other form a team: 1 & 3 vs. 2 & 4 (& 6). */
  teamName(team) {
    const members = [];
    for (let player = team; player < this.players; player += 2) members.push(player + 1);
    return `Team ${members.join(" & ")}`;
  }

  /** Scores per team (if playing in teams) or per player, as [name, score] pairs. */
  standings() {
    if (!this.teams) return this.scores.map((score, player) => [`Player ${player + 1}`, score]);
    const totals = [0, 0];
    this.scores.forEach((score, player) => (totals[player % 2] += score));
    return totals.map((score, team) => [this.teamName(team), score]);
  }

  /** Names with the highest score (more than one on a draw). */
  leaders() {
    const standings = this.standings();
    const best = Math.max(...standings.map(([, score]) => score));
    return standings.filter(([, score]) => score === best).map(([name]) => name);
  }

  /** Add points the camera cannot see, e.g. for Weis or Stöck. */
  addBonus(player, points) {
    if (!(player >= 0 && player < this.players)) throw new Error(`No player ${player}`);
    this.scores[player] += points;
  }

  /** Register the cards detected in a new frame. Returns the tricks completed by it. */
  update(detectedCards) {
    if (this.finished) return [];
    this.recentFrames.push(new Set([...detectedCards].filter((c) => ALL_CARDS.includes(c))));
    if (this.recentFrames.length > this.stableFrames) this.recentFrames.shift();
    if (this.recentFrames.length < this.stableFrames) return [];

    const [first, ...rest] = this.recentFrames;
    const newCards = [...first]
      .filter((card) => rest.every((frame) => frame.has(card)) && !this.playedCards.has(card))
      .sort(); // only to be deterministic if several cards appear at the very same time

    const completed = [];
    for (const card of newCards) {
      this.playedCards.add(card);
      this.currentTrick.push(card);
      if (this.currentTrick.length === this.players) {
        completed.push(this.completeTrick());
        if (this.finished) break;
      }
    }
    return completed;
  }

  completeTrick() {
    const isLast = this.tricks.length + 1 === this.totalTricks;
    const winner = (this.leader + trickWinner(this.currentTrick, this.trump)) % this.players;
    const result = {
      number: this.tricks.length + 1,
      cards: [...this.currentTrick],
      leader: this.leader,
      winner,
      points: trickPoints(this.currentTrick, this.trump, isLast),
      isLast,
    };
    this.scores[winner] += result.points;
    this.tricks.push(result);
    this.currentTrick = [];
    this.leader = winner;
    return result;
  }
}
