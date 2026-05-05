// --- General UI & Bootstrap Logic (Keep) ---

document.addEventListener('DOMContentLoaded', () => {
    // 1. Icon Toggling
    document.querySelectorAll('.collapse').forEach(collapseEl => {
        const link = document.querySelector(`[href="#${collapseEl.id}"]`);
        if (!link) return;

        collapseEl.addEventListener('shown.bs.collapse', function() {
            link.setAttribute('aria-expanded', 'true');
        });

        collapseEl.addEventListener('hidden.bs.collapse', function() {
            link.setAttribute('aria-expanded', 'false');
        });
    });

    // 2. Sidebar Link Activation (Kept for visual state on full page reload)
    const currentPath = window.location.pathname;

    // Deactivate all first
    document.querySelectorAll('.nav-link.main-link, .nav-link.utility-link').forEach(l =>
        l.classList.remove('active', 'bg-secondary', 'bg-opacity-25')
    );

    // Activate the matching link and open its collapse panel
    const activeLink = document.querySelector(`.nav-link[href$="${currentPath}"]`);
    if (activeLink) {
        activeLink.classList.add('active', 'bg-secondary', 'bg-opacity-25');

        const targetCollapse = activeLink.getAttribute('data-bs-target');
        if (targetCollapse) {
            const collapseElement = document.querySelector(targetCollapse);
            if (collapseElement) {
                new bootstrap.Collapse(collapseElement, { toggle: false }).show();
            }
        }
    }

    // 3. Close sidebar on mobile after navigation
    const navLinksToCloseSidebar = document.querySelectorAll('.nav-link');
    const sidebar = document.getElementById('sidebar');

    navLinksToCloseSidebar.forEach(link => {
        link.addEventListener('click', () => {
             if (window.innerWidth < 992) {
                const offcanvasInstance = bootstrap.Offcanvas.getInstance(sidebar);
                if (offcanvasInstance) {
                    offcanvasInstance.hide();
                }
            }
        });
    });

    // 4. Initialize Chat Bubble Toggle Logic
    const chatWindow = document.getElementById('chat-window');
    const chatToggleButton = document.getElementById('chat-toggle-button');
    const closeChatButton = document.getElementById('close-chat-button');
    const chatInput = document.getElementById('user-input'); // NOTE: Using 'user-input' now

    function toggleChat() {
        if (chatWindow.classList.contains('d-none')) {
            // Open
            chatWindow.classList.remove('d-none');
            chatToggleButton.classList.add('d-none');
            // Check if chatInput exists before focusing (it should)
            if (chatInput) chatInput.focus();
        } else {
            // Close
            chatWindow.classList.add('d-none');
            chatToggleButton.classList.remove('d-none');
        }
    }

    // Attach event listeners
    if (chatToggleButton) chatToggleButton.addEventListener('click', toggleChat);
    if (closeChatButton) closeChatButton.addEventListener('click', toggleChat);

});
