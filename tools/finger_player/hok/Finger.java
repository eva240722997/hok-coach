package hok;

import java.io.DataInputStream;
import java.io.EOFException;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.RandomAccessFile;
import java.util.concurrent.locks.LockSupport;

/**
 * Plays touch frames into the tablet's touchscreen node, each at its own time.
 *
 * Run on the tablet by `hok.live.finger` (adb shell, app_process). A packet on stdin is a whole gesture:
 * one byte, the number of frames; then for each frame four bytes (how long after the frame before it, in
 * microseconds), two bytes (its length) and the frame itself -- raw input events, written to the node as
 * they are. The packet is read whole before its first frame is written, so the time between two frames is
 * kept here, on the tablet, and not by whatever carried the packet: sent frame by frame over Wi-Fi, a
 * drag and its lift arrived together often enough, and a driver that samples the panel (Flydigi's, every
 * 4.5 ms) then saw a finger go down and up in one place -- a tap, cast at nothing in particular.
 *
 * The driver looks away. Once a second it runs an outside command (`wm size`) and waits for it, 22 to 39 ms,
 * and hands on no touch until it has the answer. A rest it slept through was not seen: the finger that left the
 * button, travelled and lifted meanwhile is a tap again (2026-12-22, 00:40:37: the swords flew straight at an
 * enemy they should have curved round to, and passed him on both sides). So a rest ends only when the driver
 * has looked since it began, and that is seen, not reckoned (`Driver.looked`), so that it holds for whatever keeps
 * it. A packet of 0 frames says which processes are drivers: one byte, how many, and four bytes each, the
 * process's number; the answer is a line, `sees` or `blind`, and `blind` is said later too, when one of them has ended
 * or is no longer seen to look: whoever makes the gestures may keep their rests short only while it is watched. No
 * driver, or one that cannot be asked: the frames keep their times and nothing else.
 *
 * args: the node; optionally the frame (hex) that lifts our contact, written when stdin ends, so a server
 * that dies leaves no finger on the glass; optionally another place than /proc (the tests').
 */
public final class Finger {
    /** A wait this long between two frames of a gesture is a rest: what the finger shows in it must be seen. */
    private static final long REST = 8_000_000L;
    /** By now the driver's reading thread has taken a frame over from the kernel. */
    private static final long TAKEN = 1_500_000L;
    /** From one of our looks at the driver to the next. */
    private static final long BETWEEN = 600_000L;
    /** No rest is made longer than this, whatever the driver does. */
    private static final long MOST = 80_000_000L;
    /** After this many rests in a row in which it was not seen to look, a driver is no longer waited for. */
    private static final int ENOUGH = 4;

    private final String proc;
    private Driver[] drivers = {};
    private int unseen;

    /**
     * A mapping driver, by what the kernel says of its main thread.
     *
     * The thread lives in a loop: it sleeps until its timer's signal (every 4.5 ms, controller awake or not), once a
     * second runs its command, looks at the contacts as they are and hands them on, and sleeps again. So once it has
     * been seen asleep there and later is seen asleep there *again*, it has looked in between. Its number of sleeps
     * tells the one sleep from the other.
     */
    private static final class Driver {
        /** Where it waits for its timer (/proc/<n>/task/<n>/wchan); waiting for the command it is in a pipe. */
        private static final byte[] IDLE = "sigsuspend".getBytes();
        private static final byte[] SLEEPS = "voluntary_ctxt_switches:".getBytes();

        private final RandomAccessFile waits;
        private final RandomAccessFile status;
        private final byte[] buf = new byte[4096];
        private long slept = -1;  // its number of sleeps when it was first seen idle; -1: not yet
        private boolean looked;

        Driver(String task) throws IOException {
            waits = new RandomAccessFile(task + "/wchan", "r");
            status = new RandomAccessFile(task + "/status", "r");
        }

        /** What is on the panel now is what it is to look at. */
        void begin() {
            slept = -1;
            looked = false;
        }

        /** Whether it has looked since `begin`. The order of the questions matters, for it goes on while they are asked:
         *  the number is read after it was seen idle when it is to start from (a wake-up in between only counts for
         *  us), and before that when it is to be compared (else the new number could be that of a wait for the
         *  command, and "idle" still said of the sleep before it). */
        boolean looked() throws IOException {
            if (looked) {
                return true;
            }
            long n = sleeps();
            if (!idle()) {
                return false;
            }
            if (slept < 0) {
                slept = sleeps();
            } else if (n > slept) {
                looked = true;
            }
            return looked;
        }

        private boolean idle() throws IOException {
            waits.seek(0);
            return find(IDLE, waits.read(buf)) >= 0;
        }

        private long sleeps() throws IOException {
            status.seek(0);
            int n = status.read(buf), at = find(SLEEPS, n);
            while (at > 0 && buf[at - 1] != '\n') {  // the other line ends the same: "nonvoluntary_ctxt_switches:"
                at = find(SLEEPS, n, at + 1);
            }
            if (at < 0) {
                throw new IOException("no number of sleeps");
            }
            long out = 0;
            for (int i = at + SLEEPS.length; i < n && buf[i] != '\n'; i++) {
                if (buf[i] >= '0' && buf[i] <= '9') {
                    out = 10 * out + buf[i] - '0';
                }
            }
            return out;
        }

        private int find(byte[] what, int n) {
            return find(what, n, 0);
        }

        private int find(byte[] what, int n, int from) {
            for (int i = from; i + what.length <= n; i++) {
                int k = 0;
                while (k < what.length && buf[i + k] == what[k]) {
                    k++;
                }
                if (k == what.length) {
                    return i;
                }
            }
            return -1;
        }

        void close() throws IOException {
            waits.close();
            status.close();
        }
    }

    private Finger(String proc) {
        this.proc = proc;
    }

    public static void main(String[] args) throws Exception {
        FileOutputStream node = new FileOutputStream(args[0]);
        byte[] lift = args.length > 1 ? unhex(args[1]) : new byte[0];
        Finger me = new Finger(args.length > 2 ? args[2] : "/proc");
        DataInputStream in = new DataInputStream(System.in);
        byte[] buf = new byte[1 << 16];
        say("ready");
        try {
            while (true) {
                int n = in.readUnsignedByte();
                if (n == 0) {
                    me.watch(in);
                    continue;
                }
                int[] wait = new int[n], at = new int[n], len = new int[n];
                int used = 0;
                for (int i = 0; i < n; i++) {
                    wait[i] = in.readInt();
                    len[i] = in.readUnsignedShort();
                    if (used + len[i] > buf.length) {
                        return;  // not a packet of ours: stop rather than write what is not understood
                    }
                    in.readFully(buf, used, len[i]);
                    at[i] = used;
                    used += len[i];
                }
                long t = System.nanoTime(), written = t, late = 0;
                for (int i = 0; i < n; i++) {
                    t += wait[i] * 1000L;
                    long went = i > 0 && wait[i] * 1000L >= REST ? me.rest(written, t) : until(t);
                    late += went - t;
                    t = went;
                    node.write(buf, at[i], len[i]);
                    written = System.nanoTime();
                }
                if (n > 1) {
                    me.rest(written, written);  // the lift is to be seen too, before the next finger goes down
                }
                if (late >= 500_000L) {
                    say("late " + late / 1000);
                }
            }
        } catch (EOFException e) {
            // the server went away
        } finally {
            if (lift.length > 0) {
                node.write(lift);
            }
            node.close();
        }
    }

    /** Rest until `t`, and on until every driver has looked at what was written at `from`. Answers the time it went on:
     *  `t` itself when that was enough, so that the frames after it keep their times to it. */
    private long rest(long from, long t) {
        if (!watching()) {
            return until(t);
        }
        for (Driver d : drivers) {
            if (d != null) {
                d.begin();
            }
        }
        until(from + TAKEN);
        while (true) {
            boolean seen = looked();
            long now = System.nanoTime();
            if (seen) {
                unseen = 0;
                return now < t ? until(t) : now;
            }
            if (now - t >= MOST) {
                if (++unseen >= ENOUGH) {  // it is no longer what it was: better the plain times than this one's
                    forget();
                    say("blind");
                }
                return now;
            }
            until(now + BETWEEN);
        }
    }

    private boolean watching() {
        for (Driver d : drivers) {
            if (d != null) {
                return true;
            }
        }
        return false;
    }

    private boolean looked() {
        boolean all = true;
        for (int i = 0; i < drivers.length; i++) {
            try {
                all &= drivers[i] == null || drivers[i].looked();
            } catch (IOException e) {  // it has ended, and another may have taken its place
                drivers[i] = null;
                say("blind");
            }
        }
        return all;
    }

    private void forget() {
        for (Driver d : drivers) {
            try {
                if (d != null) {
                    d.close();
                }
            } catch (IOException e) {
                // it is not asked again either way
            }
        }
        drivers = new Driver[0];
        unseen = 0;
    }

    /** Take the drivers a packet names in place of the ones watched so far, and say whether they are seen to look: a
     *  rest may be short only when that is so. */
    private void watch(DataInputStream in) throws IOException {
        int[] pids = new int[in.readUnsignedByte()];
        for (int i = 0; i < pids.length; i++) {
            pids[i] = in.readInt();
        }
        forget();
        drivers = new Driver[pids.length];
        for (int i = 0; i < pids.length; i++) {
            try {
                drivers[i] = new Driver(proc + "/" + pids[i] + "/task/" + pids[i]);
            } catch (IOException e) {
                // it has ended, or is not ours to ask: not watched
            }
        }
        if (pids.length > 0) {
            long now = System.nanoTime();
            rest(now, now);
            boolean sees = unseen == 0;
            for (Driver d : drivers) {
                sees &= d != null;
            }
            if (!sees) {
                forget();
            }
            say(sees ? "sees" : "blind");
        }
    }

    private static void say(String what) {
        System.out.println(what);
        System.out.flush();
    }

    /** Wait until a moment of System.nanoTime(), and answer it: asleep for most of it, awake for the last third of a
     *  millisecond. Asleep a millisecond at a time: a long sleep may end late by a part of its length. */
    private static long until(long t) {
        while (true) {
            long left = t - System.nanoTime();
            if (left <= 0) {
                return t;
            }
            if (left > 400_000L) {
                LockSupport.parkNanos(Math.min(left - 300_000L, 1_000_000L));
            }
        }
    }

    private static byte[] unhex(String s) {
        byte[] out = new byte[s.length() / 2];
        for (int i = 0; i < out.length; i++) {
            out[i] = (byte) Integer.parseInt(s.substring(2 * i, 2 * i + 2), 16);
        }
        return out;
    }
}
