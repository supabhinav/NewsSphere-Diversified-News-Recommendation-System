document.addEventListener('DOMContentLoaded', function () {

    // -----------------------------------------
    // NewsSphere Login
    // -----------------------------------------

    const loginForm = document.getElementById('loginForm');

    if (loginForm) {

        loginForm.addEventListener('submit', function (event) {

            const userId = document.getElementById('user_id');
            const password = document.getElementById('password');

            if (!userId || !password) {
                return;
            }

            if (userId.value.trim() === '') {
                event.preventDefault();
                alert('Please enter your User ID.');
                return;
            }

            if (password.value.trim() === '') {
                event.preventDefault();
                alert('Please enter your password.');
                return;
            }

            // Allow Flask to handle the normal form submission.
        });
    }


    // -----------------------------------------
    // Forgot Password
    // -----------------------------------------

    const forgotPassword = document.getElementById('forgot-password');

    if (forgotPassword) {

        forgotPassword.addEventListener('click', function (event) {

            event.preventDefault();

            alert('Forgot Password functionality is not implemented yet.');

        });
    }


    // -----------------------------------------
    // Permanent Dark Theme
    // -----------------------------------------

    document.documentElement.classList.add('dark');

});