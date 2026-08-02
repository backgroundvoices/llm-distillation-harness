package com.example.adapt;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Random;

import com.example.adapt.TriageDecision.Action;

/**
 * Synthetic card transactions whose correct label is fixed by construction.
 *
 * <p>Each template belongs to exactly one action and only ever emits the signals that
 * justify it, so the label is a property of the generator rather than an opinion of a
 * model. The signal-to-action rules are the ones the teacher is prompted with:
 *
 * <ul>
 *   <li><b>block</b> — a strong signal: velocity (several purchases within minutes),
 *       gift cards, or card-not-present shipping to a foreign address.
 *   <li><b>review</b> — moderate uncertainty and no strong signal: an unfamiliar
 *       merchant, a larger-than-usual amount, card-not-present without 3-D Secure, or
 *       shipping to a new domestic address.
 *   <li><b>approve</b> — routine and in-pattern: a usual merchant, chip present, a
 *       small amount, billing-address shipping.
 * </ul>
 *
 * <p>Domestic-vs-foreign is the deliberate line between review and block for shipping:
 * "a new address in another state" is soft (review), "another country" is strong
 * (block). Without that split the two classes overlap and the labels stop being
 * defensible.
 */
public final class TransactionGenerator {

    private TransactionGenerator() {
    }

    private static final List<String> REGULAR_MERCHANTS = List.of(
            "grocery store", "pharmacy", "coffee shop", "hardware store", "gas station",
            "supermarket", "bakery", "bookstore", "dry cleaner", "garden centre");

    private static final List<String> KNOWN_RETAILERS = List.of(
            "a retailer the customer orders from monthly", "the customer's usual online grocer",
            "a subscription service billed every month", "the customer's regular pet-supply site");

    private static final List<String> DAY_TIMES = List.of(
            "8am local time", "midday", "2pm local time", "early evening", "on a Saturday morning");

    private static final List<String> UNFAMILIAR_CATEGORIES = List.of(
            "electronics", "designer handbags", "power tools", "camera equipment",
            "jewellery", "sneakers", "a laptop", "audio equipment");

    private static final List<String> FOREIGN_PLACES = List.of(
            "another country", "an address abroad", "a freight forwarder overseas");

    private static final List<String> GIFT_CARD_PHRASES = List.of(
            "gift cards", "prepaid gift cards", "prepaid debit top-ups", "digital gift vouchers");

    /**
     * A balanced, shuffled batch of labeled transactions.
     *
     * @param idPrefix prefix for the generated ids, e.g. {@code "train"} or {@code "eval"}
     * @param count    how many to generate; rounded down to a multiple of 3 so the three
     *                 actions stay balanced and accuracy is not skewed by class imbalance
     * @param seed     seed for reproducibility — the same seed yields the same batch
     */
    public static List<LabeledTransaction> generate(String idPrefix, int count, long seed) {
        if (count < 3) {
            throw new IllegalArgumentException(
                    "count must be at least 3 to cover every action, got " + count);
        }
        Random random = new Random(seed);
        int perAction = count / 3;
        List<LabeledTransaction> generated = new ArrayList<>(perAction * 3);

        for (int i = 0; i < perAction; i++) {
            generated.add(new LabeledTransaction(idPrefix + "-a" + i, approveText(random), Action.approve));
            generated.add(new LabeledTransaction(idPrefix + "-r" + i, reviewText(random), Action.review));
            generated.add(new LabeledTransaction(idPrefix + "-b" + i, blockText(random), Action.block));
        }
        Collections.shuffle(generated, random);
        return List.copyOf(generated);
    }

    private static String approveText(Random random) {
        return switch (random.nextInt(3)) {
            case 0 -> String.format(
                    "Amount $%.2f at the customer's regular %s, %s, chip present.",
                    amountBetween(random, 4, 60), pick(REGULAR_MERCHANTS, random), pick(DAY_TIMES, random));
            case 1 -> String.format(
                    "Amount $%.2f online at %s, shipping to the billing address, 3-D Secure passed.",
                    amountBetween(random, 15, 180), pick(KNOWN_RETAILERS, random));
            default -> String.format(
                    "Amount $%.2f at a %s the customer uses weekly, %s, chip present, in line with their usual spend.",
                    amountBetween(random, 6, 90), pick(REGULAR_MERCHANTS, random), pick(DAY_TIMES, random));
        };
    }

    private static String reviewText(Random random) {
        return switch (random.nextInt(4)) {
            case 0 -> String.format(
                    "Amount $%.2f at an unfamiliar online merchant, shipping to the billing address, "
                            + "first transaction today, no prior chargebacks.",
                    amountBetween(random, 120, 700));
            case 1 -> String.format(
                    "Amount $%.2f for %s — roughly %dx the customer's usual ticket — chip present at a "
                            + "store in their home city.",
                    amountBetween(random, 400, 1500), pick(UNFAMILIAR_CATEGORIES, random),
                    random.nextInt(4) + 3);
            case 2 -> String.format(
                    "Amount $%.2f online for %s, card-not-present, no 3-D Secure, shipping to the billing address.",
                    amountBetween(random, 90, 600), pick(UNFAMILIAR_CATEGORIES, random));
            default -> String.format(
                    "Amount $%.2f for %s online, shipping to a new address in another state, "
                            + "card-not-present, no 3-D Secure.",
                    amountBetween(random, 150, 900), pick(UNFAMILIAR_CATEGORIES, random));
        };
    }

    private static String blockText(Random random) {
        return switch (random.nextInt(4)) {
            case 0 -> String.format(
                    "Amount $%.2f in %s, %d purchases on this card in %d minutes, card-not-present.",
                    amountBetween(random, 400, 2500), pick(GIFT_CARD_PHRASES, random),
                    random.nextInt(5) + 3, random.nextInt(9) + 2);
            case 1 -> String.format(
                    "Amount $%.2f online for %s, shipping to %s, card-not-present.",
                    amountBetween(random, 700, 4000), pick(UNFAMILIAR_CATEGORIES, random),
                    pick(FOREIGN_PLACES, random));
            case 2 -> String.format(
                    "%d purchases totalling $%.2f in %d minutes across three unrelated merchants, "
                            + "card-not-present.",
                    random.nextInt(5) + 4, amountBetween(random, 900, 5000), random.nextInt(8) + 3);
            default -> String.format(
                    "Amount $%.2f in %s, card-not-present, on an account opened %d days ago.",
                    amountBetween(random, 300, 2200), pick(GIFT_CARD_PHRASES, random),
                    random.nextInt(20) + 2);
        };
    }

    private static double amountBetween(Random random, int minInclusive, int maxExclusive) {
        return minInclusive + random.nextDouble() * (maxExclusive - minInclusive);
    }

    private static String pick(List<String> options, Random random) {
        return options.get(random.nextInt(options.size()));
    }
}
