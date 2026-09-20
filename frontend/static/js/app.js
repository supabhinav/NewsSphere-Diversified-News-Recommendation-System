document.addEventListener('DOMContentLoaded', function () {

    /*
     * NewsSphere Frontend JavaScript
     * --------------------------------
     * The application uses a permanent dark theme.
     * Login is handled directly by Flask through
     * the normal HTML form submission.
     */


    // -----------------------------------------
    // News Item Interaction
    // -----------------------------------------

    const newsItems = document.querySelectorAll('.news-item');

    newsItems.forEach(function (item) {
        item.addEventListener('mouseenter', function () {
            item.classList.add('news-hover');
        });

        item.addEventListener('mouseleave', function () {
            item.classList.remove('news-hover');
        });
    });


    // -----------------------------------------
    // Login Form
    // -----------------------------------------

    const loginForm = document.querySelector('form');

    if (loginForm) {

        /*
         * Do not prevent the default form submission.
         *
         * Flask handles:
         * POST /login
         *
         * and receives:
         * user_id
         * password
         */

        loginForm.addEventListener('submit', function () {

            const userId = document.querySelector('#user_id');
            const password = document.querySelector('#password');

            if (userId && password) {

                if (userId.value.trim() === '') {
                    alert('Please enter your User ID.');
                    return;
                }

                if (password.value.trim() === '') {
                    alert('Please enter your password.');
                    return;
                }
            }

        });

    }


    // -----------------------------------------
    // NewsSphere Theme
    // -----------------------------------------

    /*
     * NewsSphere uses a permanent dark theme.
     * No light/dark toggle is required.
     */

    document.documentElement.classList.add('dark');

});