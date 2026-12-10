function bindResolutionControls(sizes, maxPixels) {
    const width = document.querySelector("#output-width input");
    const height = document.querySelector("#output-height input");
    const feedback = document.getElementById("resolution-feedback");
    const generate = document.getElementById("generate-person");
    const allSides = sizes.map(([side]) => side);

    // A disabled fieldset also blocks keyboard activation. Gradio still controls
    // the button's own disabled state for preview mode and person selection.
    const gate = document.createElement("fieldset");
    gate.style.display = "contents";
    generate.before(gate);
    gate.append(generate);

    function setBounds(input, otherSide) {
        // Every supported size can also be selected in the opposite orientation.
        const compatible = sizes.filter(([, other]) => other === otherSide).map(([side]) => side);
        const sides = compatible.length ? compatible : allSides;
        input.min = Math.min(...sides);
        input.max = Math.max(...sides);
    }

    function update() {
        const w = width.valueAsNumber;
        const h = height.valueAsNumber;
        setBounds(width, h);
        setBounds(height, w);
        const valid = sizes.some(([x, y]) => x === w && y === h);
        gate.disabled = !valid;
        generate.style.opacity = valid ? "" : "0.5";
        for (const input of [width, height]) {
            input.setAttribute("aria-invalid", String(!input.validity.valid));
        }

        const total = w * h;
        if (!Number.isFinite(w) || !Number.isFinite(h)) {
            feedback.textContent = "Enter both width and height.";
            return;
        }
        const count = total.toLocaleString("en-US");
        const limit = maxPixels.toLocaleString("en-US");
        if (valid) {
            feedback.textContent = count + " / " + limit + " pixels";
            return;
        }
        const distance = ([x, y]) => Math.hypot(x - w, y - h);
        const [x, y] = sizes.reduce((a, b) => distance(a) <= distance(b) ? a : b);
        const reason = total > maxPixels ? count + " pixels exceed the " + limit + "-pixel limit. " : "";
        feedback.textContent = reason + "Nearest valid size: " + x + " × " + y + " px.";
    }

    for (const input of [width, height]) {
        input.required = true;
        input.setAttribute("aria-describedby", feedback.id);
        input.addEventListener("input", update);
        input.addEventListener("change", update);
    }
    update();
}
