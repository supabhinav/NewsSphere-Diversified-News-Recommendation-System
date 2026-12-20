/*
 * The slide-out panel: the reader's account on every screen, and the
 * sections too on phones. Clicking the avatar (or the menu button on a
 * phone) opens it; the close button, Esc or a click outside closes it.
 * Without this script the avatar is a plain link to the profile page.
 */
(function () {
    "use strict";

    var panel = document.getElementById("account-panel");
    if (!panel || typeof panel.showModal !== "function") {
        return;
    }

    var openers = document.querySelectorAll("[data-open-panel]");
    var reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
    var opener = null;

    function setExpanded(value) {
        openers.forEach(function (button) {
            button.setAttribute("aria-expanded", value ? "true" : "false");
        });
    }

    function open(from) {
        opener = from;
        if (panel.open) {
            return;
        }
        panel.classList.remove("closing");
        panel.showModal();
        setExpanded(true);
        // Never leave it half slid in where animations stall.
        window.setTimeout(finishAnimations, 300);
    }

    function finishAnimations() {
        if (typeof panel.getAnimations !== "function") {
            return;
        }
        panel.getAnimations({ subtree: true }).forEach(function (animation) {
            if (!panel.classList.contains("closing")) {
                animation.finish();
            }
        });
    }

    function close() {
        if (!panel.open || panel.classList.contains("closing")) {
            return;
        }
        if (reduceMotion.matches) {
            shut();
            return;
        }
        // Slide out first, then close. The timer also closes it where the
        // animation never runs (a background tab, animations turned off).
        panel.classList.add("closing");
        var timer = window.setTimeout(finish, 250);
        panel.addEventListener("animationend", finish);

        function finish() {
            window.clearTimeout(timer);
            panel.removeEventListener("animationend", finish);
            panel.classList.remove("closing");
            shut();
        }
    }

    function shut() {
        panel.close();
        setExpanded(false);
        // Back to the button that opened it, for keyboard users.
        if (opener && opener.offsetParent !== null) {
            opener.focus();
        }
    }

    setExpanded(false);

    openers.forEach(function (button) {
        button.addEventListener("click", function (event) {
            // Ctrl-click or a middle click still opens the profile page.
            if (event.button !== 0 || event.ctrlKey || event.metaKey || event.shiftKey) {
                return;
            }
            event.preventDefault();
            open(button);
        });
    });

    panel.querySelectorAll("[data-close-panel]").forEach(function (button) {
        button.addEventListener("click", close);
    });

    // The backdrop belongs to the dialog itself, so a click there has
    // the dialog as its target; clicks inside land on its contents.
    panel.addEventListener("click", function (event) {
        if (event.target === panel) {
            close();
        }
    });

    // Esc: slide out like the other ways of closing.
    panel.addEventListener("cancel", function (event) {
        event.preventDefault();
        close();
    });

    panel.addEventListener("close", function () {
        setExpanded(false);
    });
})();
