def expand_query(query):
    """
    Targeted query expansion — only add terms that are
    specific enough not to cause false positives.
    """
    q = query.lower()
    additions = []

    # "create account" → add only account-creation specific terms
    if 'create' in q and 'account' in q:
        additions.extend(['provision', 'new user', 'useradd', 'adduser'])

    # "create" alone (not account context)
    elif 'create' in q:
        additions.extend(['add', 'new', 'provision'])

    # specific system names — expand to their full context
    if 'bhairav' in q and 'account' in q and 'create' in q:
        additions.extend(['faculty', 'staff', 'useradd', 'createusernpasswd'])

    if 'sandesh' in q and 'account' in q:
        additions.extend(['ldap', 'scripts', 'createusernpasswd'])

    if 'ldap' in q and 'create' in q:
        additions.extend(['ldapadd', 'slapadd', 'scripts', 'useradd'])

    # network/connectivity issues
    if 'not working' in q or 'down' in q:
        additions.extend(['troubleshoot', 'unreachable', 'offline'])

    if 'wifi' in q or 'wireless' in q:
        additions.extend(['access point', 'ap', 'wlan', 'ssid'])

    if 'mailing list' in q:
        additions.extend(['mailman', 'listserv', 'subscribe'])

    if 'block' in q and 'ip' in q:
        additions.extend(['iptables', 'ipset', 'fail2ban', 'firewall'])

    if 'password' in q:
        additions.extend(['passwd', 'credentials', 'reset'])

    if additions:
        return q + ' ' + ' '.join(additions)
    return q
