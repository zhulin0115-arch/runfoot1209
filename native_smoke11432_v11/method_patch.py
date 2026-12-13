"""Owned instance-method override with exact attribute-layout restoration.

Restoring an inherited method means removing only our temporary instance
override, not storing a bound method on its own instance. No simulator APIs.
"""


class MethodPatch:
    def __init__(self, owner, name, replacement):
        self.owner=owner;self.name=name;self.replacement=replacement
        self.original=None;self.had_local=False;self.local_value=None
        self.active=False;self.closed=False

    def install(self):
        if self.active or self.closed:raise RuntimeError('Patch already installed or closed')
        attributes=vars(self.owner)
        self.had_local=self.name in attributes
        self.local_value=attributes.get(self.name)
        self.original=getattr(self.owner,self.name)
        setattr(self.owner,self.name,self.replacement)
        if vars(self.owner).get(self.name) is not self.replacement:
            raise RuntimeError('Method override not observed')
        self.active=True
        return self

    def restore(self):
        if not self.active or vars(self.owner).get(self.name) is not self.replacement:
            raise RuntimeError('Refusing to overwrite an unowned method override')
        if self.had_local:setattr(self.owner,self.name,self.local_value)
        else:delattr(self.owner,self.name)  # only the override we installed
        self.active=False;self.closed=True
        # Do not retain native owners or a bound callback after restoration.
        self.owner=None;self.replacement=None;self.original=None;self.local_value=None