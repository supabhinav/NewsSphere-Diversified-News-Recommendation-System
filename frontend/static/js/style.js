// NewsSphere UI initialization

document.addEventListener('DOMContentLoaded', function () {

    // Keep the application in the NewsSphere dark theme
    document.documentElement.classList.add('dark');

    // -----------------------------------------
    // Login title animation
    // -----------------------------------------

    const title = document.getElementById('title');

    if (title) {
        const titleText = title.innerText;

        title.innerText = '';
        title.style.whiteSpace = 'nowrap';

        for (let i = 0; i < titleText.length; i++) {
            setTimeout(function () {
                title.innerText += titleText[i];
            }, i * 100);
        }
    }

});
